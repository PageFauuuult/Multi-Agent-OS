from __future__ import annotations

import json
import re
from typing import Any

from agents.AgentState import (
    AgentState,
    AnalysisNote,
    ResearchResult,
    TaskItem,
    TaskStatus,
    TaskType,
)
from infra.llm_client import AsyncLLMClient
from agent.core.tools import mark_task_done, mark_task_failed, clean_text

from observability.observability import log_agent_step
from opentelemetry import trace

tracer = trace.get_tracer(__name__)

class AnalysisAgent:
    """
    负责读取 research 结果，对证据进行归纳、比较、总结，产出结构化 AnalysisNote。
    """

    def __init__(
        self,
        llm_client: AsyncLLMClient,
        *,
        max_evidences_per_task: int = 5,
        min_confidence: float = 0.0,
    ) -> None:
        self._llm_client = llm_client
        self._max_evidences_per_task = max_evidences_per_task
        self._min_confidence = min_confidence

    async def run(self, state: AgentState, task: TaskItem) -> AnalysisNote:
        with tracer.start_as_current_span("analyst.run") as span:
            span.set_attribute("session_id", state.session_id)
            span.set_attribute("task_id", task.task_id)

            try:
                # 调用核心业务逻辑
                result = await self._run_core(state, task)

                # 记录分析质量指标
                span.set_attribute("confidence", result.confidence)
                span.set_attribute("missing_info_count", len(result.missing_info))
                span.set_attribute("key_points_count", len(result.key_points))
                span.set_attribute("success", True)

                log_agent_step(
                    agent_name="analyst",
                    state=state,
                    output_summary=result.summary,
                    success=True
                )
                return result

            except Exception as e:
                span.set_attribute("success", False)
                span.set_attribute("error_message", str(e))

                log_agent_step(
                    agent_name="analyst",
                    state=state,
                    output_summary="",
                    success=False,
                    error_message=str(e)
                )
                raise

    async def _run_core(self, state: AgentState, task: TaskItem) -> AnalysisNote:
        """ 执行一次 analysis 任务 """
        if task.task_type != TaskType.ANALYSIS:
            raise ValueError(f"AnalysisAgent 只能处理 analysis 任务，收到: {task.task_type}")

        task.status = TaskStatus.RUNNING
        task.assignee = "analyst"
        state.active_task_id = task.task_id
        state.current_stage = "analyst"

        try:
            related_results = self._collect_related_research_results(state, task)
            prompt = self._build_prompt(state, task, related_results)

            raw_output = await self._llm_client.generate(
                prompt=prompt,
                system_prompt="你是一个严谨的分析员，负责基于已有研究证据做结构化分析，不得编造证据。",
                temperature=0.1,
            )

            note = self._parse_analysis_note(task.task_id, raw_output)

            # 兜底：如果模型输出异常，至少给一个保底结果
            if note is None:
                note = self._fallback_analysis(task.task_id, related_results)

            # 最低置信度保护
            if note.confidence < self._min_confidence:
                note.confidence = self._min_confidence

            state.analysis_results[task.task_id] = note
            mark_task_done(state, task)

            return note

        except Exception as e:
            mark_task_failed(state, task, str(e))
            raise

    def _collect_related_research_results(
        self,
        state: AgentState,
        task: TaskItem,
    ) -> list[ResearchResult]:
        """ 收集当前分析任务依赖的 research 结果 """
        results: list[ResearchResult] = []

        if task.depends_on:
            for task_id in task.depends_on:
                res = state.research_results.get(task_id)
                if res is not None:
                    results.append(res)

        if not results:
            results = list(state.research_results.values())

        return results

    def _build_prompt(
        self,
        state: AgentState,
        task: TaskItem,
        research_results: list[ResearchResult],
    ) -> str:
        """ 构造分析提示词，要求模型输出 JSON """
        research_text = self._format_research_results(research_results)

        return f"""
            你是一个多智能体系统中的 Analyst。
            
            你的任务：
            基于已有 research 结果，对当前任务做总结、归纳、比较和提炼，
            输出结构化分析结论，供 Supervisor 和最终回答模块使用。
            
            要求：
            1. 只能基于给定 research 结果分析，不得编造事实
            2. 如果证据不足，请明确写入 missing_info
            3. confidence 取值范围是 0 到 1
            4. 输出必须是 JSON 对象，不要输出解释，不要输出 Markdown 代码块
            
            请严格按如下格式输出：
            {{
              "summary": "总体分析结论",
              "key_points": [
                "关键点1",
                "关键点2"
              ],
              "missing_info": [
                "仍然缺失的信息"
              ],
              "confidence": 0.85
            }}
            
            用户原始问题：
            {state.user_query}
            
            当前分析任务标题：
            {task.title}
            
            当前分析任务描述：
            {task.description}
            
            可用的 research 结果：
            {research_text}
                    """.strip()

    def _format_research_results(self, research_results: list[ResearchResult]) -> str:
        """ 将 research 结果整理成紧凑文本，提供给 Analyst 使用 """
        if not research_results:
            return "无可用 research 结果。"

        lines: list[str] = []

        for idx, result in enumerate(research_results, start=1):
            lines.append(f"[Research Result {idx}]")
            lines.append(f"task_id: {result.task_id}")
            if result.summary:
                lines.append(f"summary: {result.summary}")
            if result.query_used:
                lines.append(f"query_used: {' | '.join(result.query_used)}")

            evidences = result.evidences[:self._max_evidences_per_task]
            if not evidences:
                lines.append("evidences: 无")
            else:
                lines.append("evidences:")
                for ev_idx, ev in enumerate(evidences, start=1):
                    chunk = ev.chunk
                    snippet = self._truncate_text(chunk.text, max_length=300)
                    lines.append(
                        f"  - [{ev_idx}] chunk_id={chunk.chunk_id}, "
                        f"score={chunk.score:.4f}, source={chunk.source}, text={snippet}"
                    )

            lines.append("")

        return "\n".join(lines).strip()

    def _parse_analysis_note(self, task_id: str, text: str) -> AnalysisNote | None:
        """ 从模型输出中解析 AnalysisNote """
        json_text = self._extract_json_block(text)
        if not json_text:
            return None

        try:
            data = json.loads(json_text)
        except Exception:
            return None

        if not isinstance(data, dict):
            return None

        summary = clean_text(data.get("summary", ""))
        key_points = self._normalize_str_list(data.get("key_points", []))
        missing_info = self._normalize_str_list(data.get("missing_info", []))
        try:
            confidence = float(data.get("confidence", 0.0))
        except Exception:
            confidence = 0.0

        # 限制 confidence 范围
        confidence = max(0.0, min(1.0, confidence))

        return AnalysisNote(
            task_id=task_id,
            summary=summary,
            key_points=key_points,
            missing_info=missing_info,
            confidence=confidence,
        )

    def _fallback_analysis(
        self,
        task_id: str,
        research_results: list[ResearchResult],
    ) -> AnalysisNote:
        """ 当模型分析输出异常时，给一个保底分析结果 """
        if not research_results:
            return AnalysisNote(
                task_id=task_id,
                summary="当前没有可用的 research 结果，无法形成有效分析。",
                key_points=[],
                missing_info=["缺少基础 research 结果"],
                confidence=0.1,
            )

        key_points: list[str] = []
        for result in research_results:
            if result.summary:
                key_points.append(result.summary)
            if len(key_points) >= 3:
                break

        return AnalysisNote(
            task_id=task_id,
            summary="已基于现有 research 结果生成初步分析，但可能仍需补充信息。",
            key_points=key_points,
            missing_info=[],
            confidence=0.5,
        )

    @staticmethod
    def _extract_json_block(text: str) -> str:
        """ 尝试从模型输出中提取 JSON 对象 """
        text = text.strip()

        code_block_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if code_block_match:
            return code_block_match.group(1).strip()

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and start < end:
            return text[start:end + 1].strip()

        return text

    @staticmethod
    def _normalize_str_list(value: Any) -> list[str]:
        """ 规范化字符串列表 """
        if not isinstance(value, list):
            return []

        results: list[str] = []
        for item in value:
            if not isinstance(item, str):
                continue
            cleaned = AnalysisAgent._clean_text(item)
            if cleaned:
                results.append(cleaned)
        return results

    @staticmethod
    def _truncate_text(text: str, max_length: int = 300) -> str:
        """ 截断文本，避免 prompt 过长 """
        text = text.strip()
        if len(text) <= max_length:
            return text
        return text[:max_length] + "..."