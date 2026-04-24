from __future__ import annotations

import uuid
from typing import Optional

from agents.AgentState import (
    AgentState,
    EvidenceItem,
    ResearchResult,
    TaskItem,
    TaskStatus,
    TaskType,
)
from rag.advenced_rag import AdvancedRAG
from rag.retriever.RetrievedChunk import RetrievedChunk
from agent.core.tools import mark_task_done, mark_task_failed

from observability.observability import log_agent_step
from opentelemetry import trace

tracer = trace.get_tracer(__name__)

class ResearchAgent:
    """
    接收一个 research 类型任务，调用 AdvancedRAG，再将结果包装为第三阶段的 ResearchResult
    """

    def __init__(
        self,
        rag: AdvancedRAG | None = None,
        *,
        default_top_k: int = 5,
        enable_query_transform: bool = True,
        auto_init_rag: bool = True,
    ) -> None:
        self._rag = rag or AdvancedRAG(enable_query_transform=enable_query_transform)
        self._default_top_k = default_top_k
        self._enable_query_transform = enable_query_transform
        self._auto_init_rag = auto_init_rag
        self._initialized = False

    async def run(
            self,
            state: AgentState,
            task: TaskItem,
            *,
            top_k: Optional[int] = None,
    ) -> ResearchResult:
        """ 执行一次 research 任务 """
        query = self._build_query(state, task)

        with tracer.start_as_current_span("researcher.run") as span:
            span.set_attribute("session_id", state.session_id)
            span.set_attribute("task_id", task.task_id)
            span.set_attribute("query", query)

            try:
                # 调用核心业务逻辑
                result = await self._run_core(state, task, top_k=top_k)

                # 提取追踪指标
                evidence_count = len(result.evidences)
                highest_score = result.evidences[0].chunk.score if evidence_count > 0 else 0.0

                span.set_attribute("evidence_count", evidence_count)
                span.set_attribute("highest_score", highest_score)
                span.set_attribute("success", True)

                # 双路日志记录
                log_agent_step(
                    agent_name="researcher",
                    state=state,
                    output_summary=result.summary,
                    success=True
                )
                return result

            except Exception as e:
                span.set_attribute("success", False)
                span.set_attribute("error_message", str(e))

                log_agent_step(
                    agent_name="researcher",
                    state=state,
                    output_summary="",
                    success=False,
                    error_message=str(e)
                )
                raise

    async def _run_core(
        self,
        state: AgentState,
        task: TaskItem,
        *,
        top_k: Optional[int] = None,
    ) -> ResearchResult:
        if task.task_type != TaskType.RESEARCH:
            raise ValueError(f"ResearchAgent 只能处理 research 任务，收到: {task.task_type}")

        await self._ensure_ready()

        # 标记任务运行中
        task.status = TaskStatus.RUNNING
        task.assignee = "researcher"
        state.active_task_id = task.task_id
        state.current_stage = "researcher"

        query = self._build_query(state, task)
        _top_k = top_k or self._default_top_k

        try:
            rag_result = await self._rag.run(
                query,
                enable_query_transform=self._enable_query_transform,
                top_k=_top_k,
            )

            evidences = self._convert_evidences(task.task_id, rag_result.reranked_results)
            summary = self._build_summary(task, evidences)

            result = ResearchResult(
                task_id=task.task_id,
                query_used=[query],
                evidences=evidences,
                rag_result=rag_result,
                summary=summary,
            )

            # 写回全局状态
            state.research_results[task.task_id] = result
            mark_task_done(state, task)

            return result

        except Exception as e:
            mark_task_failed(state, task, str(e))
            raise

    async def _ensure_ready(self) -> None:
        """ 确保底层 AdvancedRAG 已初始化 """
        if not self._auto_init_rag:
            return

        if self._initialized:
            return

        await self._rag.init()
        self._initialized = True

    def _build_query(self, state: AgentState, task: TaskItem) -> str:
        """
        构造送给 AdvancedRAG 的查询语句。
        第一版先直接使用任务描述；
        如果后面你想增强，也可以拼入用户原始问题和上下文。
        """
        description = (task.description or "").strip()
        if description:
            return description

        return state.user_query.strip()

    def _convert_evidences(
        self,
        task_id: str,
        chunks: list[RetrievedChunk],
    ) -> list[EvidenceItem]:
        """
        将第二阶段返回的 RetrievedChunk 列表包装成第三阶段 EvidenceItem。
        """
        evidences: list[EvidenceItem] = []
        for chunk in chunks:
            evidences.append(
                EvidenceItem(
                    evidence_id=self._generate_evidence_id(),
                    task_id=task_id,
                    chunk=chunk,
                )
            )
        return evidences

    def _build_summary(
        self,
        task: TaskItem,
        evidences: list[EvidenceItem],
    ) -> str:
        """
        为当前 research 结果生成一个轻量摘要。
        第一版先不用额外 LLM，总结结果数量和最高分证据即可。
        """
        if not evidences:
            return f"任务《{task.title}》未检索到有效证据。"

        best = evidences[0].chunk
        return (
            f"任务《{task.title}》完成，共检索到 {len(evidences)} 条候选证据；"
            f"首条证据 chunk_id={best.chunk_id}，score={best.score:.4f}。"
        )

    @staticmethod
    def _generate_evidence_id() -> str:
        """ 生成证据 ID """
        return f"evi_{uuid.uuid4().hex[:10]}"