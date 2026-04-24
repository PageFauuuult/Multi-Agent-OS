from __future__ import annotations

import uuid
from typing import Any

from agent.core.AgentState import AgentState, PlanResult, TaskItem, TaskType
from agent.core.tools import clean_text, extract_json_data
from agent.mcp.registry import ToolRegistry
from infra.llm_client import AsyncLLMClient
from observability.observability import log_agent_step

from opentelemetry import trace
tracer = trace.get_tracer(__name__)

class Planner:
    """Create structured task plans from user queries."""

    def __init__(
        self,
        llm_client: AsyncLLMClient,
        *,
        max_tasks: int = 8,
        registry: ToolRegistry | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._max_tasks = max_tasks
        self._registry = registry

    async def plan(self, state: AgentState) -> PlanResult:
        with tracer.start_as_current_span("planner.plan") as span:
            span.set_attribute("session_id", state.session_id)

            if not user_query:
                span.add_event("planner.empty_query")
                return PlanResult(
                    goal="",
                    strategy="direct_answer",
                    reasoning="User query is empty.",
                    tasks=[],
                )

            prompt = self._build_prompt(state)
            span.add_event("planner.llm.start", {"prompt_len": len(prompt)})

            try:
                result = await self._llm_client.generate(
                    prompt=prompt,
                    system_prompt="你是多智能体系统中的任务规划器，负责将复杂问题拆解为可执行任务。",
                    temperature=0.1,
                )
                span.add_event("planner.llm.done", {"output_len": len(result or "")})

                plan = self._parse_plan_json(result)

                if plan is not None:
                    log_agent_step(
                        agent_name="planner",
                        state=state,
                        output_summary=str(plan),
                        success=True
                    )
                    return plan
            except Exception as exc:
                log_agent_step(
                    agent_name="planner",
                    state=state,
                    output_summary="",
                    success=False,
                    error_message=str(exc)
                )

            return self._fallback_plan(user_query)

    def _build_prompt(self, state: AgentState) -> str:
        history_text = self._format_messages(state)
        tools_text = (
            self._registry.render_tools_for_llm()
            if self._registry is not None
            else "No tool registry injected. Prefer non-tool tasks unless necessary."
        )

        return f"""
            你是企业级多智能体系统中的 Planner。
            请根据用户问题输出结构化执行计划。
            
            规则：
            1. 判断问题是简单还是复杂。
            2. 简单问题可仅输出一个 answer 任务。
            3. 复杂问题可拆为 research / analysis / tools / answer。
            4. task_type 仅允许：research, analysis, tools, answer。
            5. depends_on 使用 task_1/task_2 占位符。
            6. 任务总数不超过 {self._max_tasks}。
            7. 输出必须是 JSON 对象，不要输出解释。
            8. 每个任务必须包含 title/description/task_type/depends_on/priority。
            9. tools 任务必须包含 tool_name/tool_arguments。
            10. 非 tools 任务不要输出 tool_name/tool_arguments。
            11. 仅使用系统真实存在的工具，不要虚构工具。
            
            可用工具：
            {tools_text}
            
            严格输出格式：
            {{
              "goal": "总目标",
              "strategy": "direct_answer | research_first | tool_first | decompose_and_analyze",
              "reasoning": "规划原因",
              "tasks": [
                {{
                  "title": "任务标题",
                  "description": "任务描述",
                  "task_type": "research",
                  "depends_on": [],
                  "priority": 1
                }}
              ]
            }}
            
            用户问题：
            {state.user_query}
            
            对话历史：
            {history_text}
            """.strip()

    def _format_messages(self, state: AgentState) -> str:
        if not state.messages:
            return "无"

        lines: list[str] = []
        for msg in state.messages[-10:]:
            name_part = f"({msg.name})" if msg.name else ""
            lines.append(f"{msg.role}{name_part}: {msg.content}")
        return "\n".join(lines)

    def _parse_plan_json(self, text: str) -> PlanResult | None:
        data = extract_json_data(text)
        if not isinstance(data, dict):
            return None

        goal = clean_text(data.get("goal", ""))
        strategy = clean_text(data.get("strategy", "direct_answer"))
        reasoning = clean_text(data.get("reasoning", ""))

        raw_tasks = data.get("tasks", [])
        if not isinstance(raw_tasks, list):
            raw_tasks = []

        parsed_tasks: list[TaskItem] = []
        task_id_map: dict[str, str] = {}

        for idx, raw in enumerate(raw_tasks[: self._max_tasks], start=1):
            if not isinstance(raw, dict):
                continue
            placeholder = f"task_{idx}"
            task_id_map[placeholder] = self._generate_task_id()

        valid_index = 1
        for raw in raw_tasks[: self._max_tasks]:
            if not isinstance(raw, dict):
                continue
            placeholder = f"task_{valid_index}"
            task = self._build_task_item(raw, task_id_map, placeholder)
            parsed_tasks.append(task)
            valid_index += 1

        if not parsed_tasks and goal:
            return self._fallback_plan(goal)

        return PlanResult(
            goal=goal,
            strategy=strategy or "direct_answer",
            reasoning=reasoning,
            tasks=parsed_tasks,
        )

    def _build_task_item(
        self,
        raw: dict[str, Any],
        task_id_map: dict[str, str],
        placeholder: str,
    ) -> TaskItem:
        title = clean_text(raw.get("title", "")) or "未命名任务"
        description = clean_text(raw.get("description", "")) or title
        task_type = self._normalize_task_type(raw.get("task_type", "answer"))
        try:
            priority = int(raw.get("priority", 0))
        except Exception:
            priority = 0

        raw_depends_on = raw.get("depends_on", [])
        depends_on: list[str] = []
        if isinstance(raw_depends_on, list):
            for item in raw_depends_on:
                if not isinstance(item, str):
                    continue
                ref = item.strip()
                if ref in task_id_map:
                    depends_on.append(task_id_map[ref])

        tool_name = clean_text(raw.get("tool_name", ""))
        tool_arguments: dict[str, Any] = {}
        raw_arguments = raw.get("tool_arguments", {})
        if isinstance(raw_arguments, dict):
            for key, value in raw_arguments.items():
                if isinstance(key, str):
                    tool_arguments[key] = value

        return TaskItem(
            task_id=task_id_map[placeholder],
            title=title,
            description=description,
            task_type=task_type,
            depends_on=depends_on,
            priority=priority,
            tool_name=tool_name,
            tool_arguments=tool_arguments,
            tool_call_raw=raw,
        )

    def _fallback_plan(self, user_query: str) -> PlanResult:
        simple = self._looks_simple(user_query)

        if simple:
            task = TaskItem(
                task_id=self._generate_task_id(),
                title="生成最终答案",
                description=user_query,
                task_type=TaskType.ANSWER,
                priority=1,
            )
            return PlanResult(
                goal=user_query,
                strategy="direct_answer",
                reasoning="问题较短且目标单一，使用直接回答策略。",
                tasks=[task],
            )

        research_task = TaskItem(
            task_id=self._generate_task_id(),
            title="检索相关信息",
            description=f"检索与该问题相关的背景知识和关键事实：{user_query}",
            task_type=TaskType.RESEARCH,
            priority=1,
        )
        analysis_task = TaskItem(
            task_id=self._generate_task_id(),
            title="整理与分析结果",
            description="基于检索结果进行归纳、比较和总结，提炼可回答问题的要点。",
            task_type=TaskType.ANALYSIS,
            depends_on=[research_task.task_id],
            priority=2,
        )
        answer_task = TaskItem(
            task_id=self._generate_task_id(),
            title="生成最终答案",
            description="结合研究和分析结果输出最终回答。",
            task_type=TaskType.ANSWER,
            depends_on=[analysis_task.task_id],
            priority=3,
        )

        return PlanResult(
            goal=user_query,
            strategy="decompose_and_analyze",
            reasoning="问题可能需要检索与分析，采用研究-分析-回答三段式。",
            tasks=[research_task, analysis_task, answer_task],
        )

    def _looks_simple(self, query: str) -> bool:
        q = query.strip()
        if len(q) <= 18:
            return True

        complex_markers = [
            "比较",
            "对比",
            "区别",
            "分别",
            "然后",
            "并且",
            "同时",
            "步骤",
            "方案",
            "设计",
            "总结",
            "分析",
            "调研",
            "给出建议",
            "优缺点",
        ]
        return not any(marker in q for marker in complex_markers)

    def _normalize_task_type(self, value: Any) -> TaskType:
        if not isinstance(value, str):
            return TaskType.ANSWER

        normalized = value.strip().lower()
        mapping = {
            "research": TaskType.RESEARCH,
            "analysis": TaskType.ANALYSIS,
            "tools": TaskType.TOOL,
            "answer": TaskType.ANSWER,
            "plan": TaskType.PLAN,
        }
        return mapping.get(normalized, TaskType.ANSWER)

    @staticmethod
    def _generate_task_id() -> str:
        return f"task_{uuid.uuid4().hex[:8]}"
