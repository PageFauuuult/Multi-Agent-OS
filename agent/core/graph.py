from __future__ import annotations

from typing import Any, Callable, Optional
from langgraph.graph import StateGraph, START, END
from agents.AgentState import AgentState, Message, TaskStatus, TaskType
from agents.planner import Planner
from agents.supervisor import Supervisor
from agents.researcher import ResearchAgent
from agents.analyst import AnalysisAgent

class MultiAgentGraphBuilder:
    """ 第三阶段 LangGraph 编排器 """

    def __init__(
        self,
        *,
        planner: Planner,
        supervisor: Supervisor,
        researcher: ResearchAgent,
        analyst: AnalysisAgent,
        executor: Any | None = None,
        max_steps: int = 30,
        final_answer_builder: Optional[Callable[[AgentState], str]] = None,
    ) -> None:
        """
        :param planner: Planner 实例
        :param supervisor: Supervisor 实例
        :param researcher: ResearchAgent 实例
        :param analyst: AnalysisAgent 实例
        :param executor: 可选，后续接 ExecutionAgent
        :param max_steps: 最大流转步数，防止图死循环
        :param final_answer_builder: 可选，自定义最终答案拼装函数
        """
        self._planner = planner
        self._supervisor = supervisor
        self._researcher = researcher
        self._analyst = analyst
        self._executor = executor
        self._max_steps = max_steps
        self._final_answer_builder = final_answer_builder or self._default_build_final_answer

    def build(self):
        """ 构建并返回编译后的 LangGraph """
        graph = StateGraph(AgentState)  # LangGraph 强制要求定义一个 全局状态

        # ---- 注册节点 ----
        graph.add_node("supervisor", self._supervisor_node)
        graph.add_node("planner", self._planner_node)
        graph.add_node("researcher", self._researcher_node)
        graph.add_node("analyst", self._analyst_node)
        graph.add_node("executor", self._executor_node)
        graph.add_node("finalize", self._finalize_node)

        # ---- 起点 ----
        graph.add_edge(START, "supervisor")

        # ---- Supervisor 条件路由 ----
        graph.add_conditional_edges(
            "supervisor",
            self._route_from_supervisor,
            # 第三个参数是路由表
            {
                "planner": "planner",
                "researcher": "researcher",
                "analyst": "analyst",
                "executor": "executor",
                "finalize": "finalize",
            },
        )

        # ---- Worker / Planner 执行后统一回到 Supervisor 做 review ----
        graph.add_edge("planner", "supervisor")
        graph.add_edge("researcher", "supervisor")
        graph.add_edge("analyst", "supervisor")
        graph.add_edge("executor", "supervisor")

        # ---- 最终结束 ----
        graph.add_edge("finalize", END)

        return graph.compile()

    # ------------------------------------------------------------------
    # 各节点实现
    # ------------------------------------------------------------------

    async def _supervisor_node(self, state: AgentState) -> AgentState:
        """ Supervisor 节点：负责在每一轮根据当前状态决定下一步去哪里 """
        # 步数加一
        state.step_count += 1

        # 超过最大步数，直接进入 finalize，防止死循环
        if state.step_count >= self._max_steps:
            state.current_stage = "finalize"
            return state

        # 根据当前状态决定下一步进入哪个节点
        decision = await self._supervisor.route(state)
        state.current_stage = decision.next_node
        state.last_route = decision
        return state

    async def _planner_node(self, state: AgentState) -> AgentState:
        """ Planner 节点：生成结构化 plan，并写回 state """
        plan = await self._planner.plan(state)

        # plan 合法性检测
        if state.plan is None:
            raise ValueError("Planner 未生成有效 plan")
        if not state.tasks:
            raise ValueError("Planner 未生成任何 tasks")
        task_ids = {task.task_id for task in state.tasks}
        if len(task_ids) != len(state.tasks):
            raise ValueError("任务 task_id 存在重复")
        for task in state.tasks:
            for dep in task.depends_on:
                if dep not in task_ids:
                    raise ValueError(f"任务 {task.task_id} 依赖不存在的 task_id: {dep}")

        state.plan = plan
        state.tasks = plan.tasks
        state.current_stage = "planner"

        # 往 AgentState 里追加一条记录
        self._append_system_message(
            state,
            name="planner",
            content=f"已生成执行计划：goal={plan.goal}，tasks={len(plan.tasks)}",
        )

        # Planner 的工作不是一个实际执行一个任务，所以不需要让 supervisor 复查，直接通过 edge 进入 supervisor
        return state

    async def _researcher_node(self, state: AgentState) -> AgentState:
        """ Researcher 节点：执行一个 research 任务，然后调用 supervisor.review() 决定下一步 """
        # 获取 research 任务
        task = self._get_active_task(state, TaskType.RESEARCH, "researcher")
        if task is None:
            review = await self._supervisor.review(state)
            state.current_stage = review.next_node
            state.last_route = review
            return state

        # 执行 research 任务
        await self._researcher.run(state, task)
        # 往 AgentState 里追加一条记录
        self._append_system_message(
            state,
            name="researcher",
            content=f"Research 任务已完成：{task.title}",
        )
        # 让 supervisor 复查并选择下一步动作
        review = await self._supervisor.review(state)
        state.current_stage = review.next_node
        state.last_route = review
        return state

    async def _analyst_node(self, state: AgentState) -> AgentState:
        """ Analyst 节点：执行一个 analysis 任务，然后调用 supervisor.review() 决定下一步 """
        # 获取 analysis 任务
        task = self._get_active_task(state, TaskType.ANALIST, "analyst")
        if task is None:
            review = await self._supervisor.review(state)
            state.current_stage = review.next_node
            state.last_route = review
            return state

        await self._analyst.run(state, task)
        self._append_system_message(
            state,
            name="analyst",
            content=f"Analysis 任务已完成：{task.title}",
        )

        review = await self._supervisor.review(state)
        state.current_stage = review.next_node
        state.last_route = review
        return state

    async def _executor_node(self, state: AgentState) -> AgentState:
        """
        Executor 节点：
        当前先保留占位实现。
        等你写完 executor.py 后，把这里接上即可。
        """
        task = self._get_active_task(state, TaskType.TOOL, "executor")
        if task is None:
            state.need_retry = True
            state.error_message = "Executor 节点未找到 active_task。"
        elif self._executor is None:
            # 暂时没有 executor，就把任务标记为 skipped / failed 二选一
            # 这里我建议先标记 skipped，避免阻塞主链调试
            task.status = TaskStatus.SKIPPED
            if task.task_id not in state.completed_task_ids:
                state.completed_task_ids.append(task.task_id)

            self._append_system_message(
                state,
                name="executor",
                content=f"Executor 尚未接入，任务已跳过：{task.title}",
            )
        else:
            await self._executor.run(state, task)
            self._append_system_message(
                state,
                name="executor",
                content=f"Tool 任务已完成：{task.title}",
            )

        review = await self._supervisor.review(state)
        state.current_stage = review.next_node
        state.last_route = review
        return state

    async def _finalize_node(self, state: AgentState) -> AgentState:
        """ Finalize 节点：汇总 research / analysis / tools 结果，生成最终答案 """
        # 生成并写入最终结果
        if not state.final_answer:
            state.final_answer = self._final_answer_builder(state)

        state.current_stage = "finalize"
        self._append_system_message(
            state,
            name="finalizer",
            content="最终答案已生成。",
        )
        return state

    # ------------------------------------------------------------------
    # 条件路由函数
    # ------------------------------------------------------------------

    def _route_from_supervisor(self, state: AgentState) -> str:
        """
        给 LangGraph 的 conditional edges 用：\n
        从 state.current_stage / state.last_route 判断应该去哪个节点。
        """
        # 优先读 last_route
        if state.last_route is not None and state.last_route.next_node:
            return state.last_route.next_node

        # 兜底使用 current_stage
        if state.current_stage in {"planner", "researcher", "analyst", "executor", "finalize"}:
            return state.current_stage

        # 默认兜底
        return "finalize"

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------

    def _get_active_task(self, state: AgentState, expected_type: str, node_name: str):
        """ 根据 state.active_task_id 找到当前任务 """
        if not state.active_task_id:
            return None

        task = None
        for t in state.tasks:
            if t.task_id == state.active_task_id:
                task = t

        if task is None:
            state.need_retry = True
            state.error_message = f"{node_name} 节点未找到 active_task。"
            return None

        if task.task_type != expected_type:
            state.need_retry = True
            state.error_message = (
                f"{node_name} 节点拿到的任务类型不匹配："
                f"expected={expected_type}, actual={task.task_type}, task_id={task.task_id}"
            )
            return None

        return task

    def _append_system_message(self, state: AgentState, *, name: str, content: str) -> None:
        """ 往状态里追加一条系统/agent 轨迹消息，方便调试 """
        state.messages.append(
            Message(
                role="assistant",
                name=name,
                content=content,
            )
        )

    def _default_build_final_answer(self, state: AgentState) -> str:
        """ 默认最终答案拼装逻辑，第一版先不用额外 LLM，先把现有中间结果整理出来 """
        lines: list[str] = []

        # 1. 优先使用 analysis 结果
        if state.analysis_results:
            lines.append("以下是基于研究与分析得到的结论：")
            for idx, note in enumerate(state.analysis_results.values(), start=1):
                lines.append(f"{idx}. {note.summary}")
                if note.key_points:
                    for point in note.key_points:
                        lines.append(f"   - {point}")

                if note.missing_info:
                    lines.append("   仍可能缺少的信息：")
                    for item in note.missing_info:
                        lines.append(f"   - {item}")

        # 2. 没有分析结果时，降级使用 research summary
        elif state.research_results:
            lines.append("以下是当前检索到的研究结果摘要：")
            for idx, result in enumerate(state.research_results.values(), start=1):
                lines.append(f"{idx}. {result.summary}")

        # 3. 没有 research / analysis 时，看看 plan
        elif state.plan is not None:
            lines.append("系统已完成任务规划，但尚未产出有效研究或分析结果。")
            lines.append(f"目标：{state.plan.goal}")
            if state.plan.reasoning:
                lines.append(f"规划说明：{state.plan.reasoning}")

        else:
            lines.append("当前还没有足够的信息生成完整答案。")

        # 4. 如果有失败任务，补充说明
        failed_tasks = [task for task in state.tasks if task.status == TaskStatus.FAILED]
        if failed_tasks:
            lines.append("")
            lines.append("以下任务执行失败：")
            for task in failed_tasks:
                lines.append(f"- {task.title}")

        # 5. 如果存在错误信息，也带上
        if state.error_message:
            lines.append("")
            lines.append(f"系统记录的最后错误：{state.error_message}")

        return "\n".join(lines).strip()


def build_multi_agent_graph(
    *,
    planner: Planner,
    supervisor: Supervisor,
    researcher: ResearchAgent,
    analyst: AnalysisAgent,
    executor: Any | None = None,
    max_steps: int = 30,
    final_answer_builder: Optional[Callable[[AgentState], str]] = None,
):
    """
    便捷函数：
    直接返回编译后的 graph。
    """
    builder = MultiAgentGraphBuilder(
        planner=planner,
        supervisor=supervisor,
        researcher=researcher,
        analyst=analyst,
        executor=executor,
        max_steps=max_steps,
        final_answer_builder=final_answer_builder,
    )
    return builder.build()