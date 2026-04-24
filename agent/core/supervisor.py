from __future__ import annotations

from agents.AgentState import (
    AgentState,
    RouteDecision,
    TaskItem,
    TaskStatus,
    TaskType,
)

# 引入 OTel 与自定义的可观测性底座
from opentelemetry import trace
from observability.observability import log_agent_step

# 初始化当前模块的 Tracer
tracer = trace.get_tracer(__name__)

class Supervisor:
    """ 多智能体系统的总调度器 """

    def __init__(self, *, max_global_retries: int = 3) -> None:
        self._max_global_retries = max_global_retries

    async def route(self, state: AgentState) -> RouteDecision:
        """ 根据当前状态，决定下一步进入哪个节点 """
        with tracer.start_as_current_span("supervisor.route") as span:
            span.set_attribute("session_id", state.session_id)

            # 调用原本的路由逻辑
            decision = await self._route_core(state)

            # 记录决策结果
            span.set_attribute("next_node", decision.next_node)
            span.set_attribute("reason", decision.reason)

            # 双路写：同时发送给 LangSmith
            log_agent_step(
                agent_name="supervisor",
                state=state,
                output_summary=f"决定路由至: {decision.next_node}。原因: {decision.reason}",
                success=True
            )
            return decision

    async def _route_core(self, state: AgentState) -> RouteDecision:
        # 1. 如果已经有最终答案，直接结束
        if state.final_answer:
            decision = RouteDecision(
                next_node="finalize",
                reason="最终答案已生成，流程结束。",
                selected_task_id=None,
            )
            state.last_route = decision
            return decision

        # 2. 如果还没有计划，先去 planner
        if state.plan is None or not state.tasks:
            decision = RouteDecision(
                next_node="planner",
                reason="当前还没有可执行计划，先进行任务规划。",
                selected_task_id=None,
            )
            state.last_route = decision
            return decision

        # 3. 如果有正在执行的任务，优先继续该任务
        running_task = self._get_running_task(state)
        if running_task is not None:
            decision = self._route_by_task(running_task, reason="存在正在执行的任务，优先继续该任务。")
            state.active_task_id = running_task.task_id
            state.current_stage = decision.next_node
            state.last_route = decision
            return decision

        # 4. 选择一个依赖已满足的 pending 任务
        next_task = self._pick_next_task(state)
        if next_task is not None:
            decision = self._route_by_task(next_task, reason="选择下一个依赖已满足的待执行任务。")
            state.active_task_id = next_task.task_id
            state.current_stage = decision.next_node
            state.last_route = decision
            return decision

        # 5. 如果没有可执行任务，但所有任务已完成，进入 finalize
        if self._all_tasks_finished(state):
            decision = RouteDecision(
                next_node="finalize",
                reason="所有任务均已完成，进入最终回答阶段。",
                selected_task_id=None,
            )
            state.last_route = decision
            return decision

        # 6. 如果没有可执行任务，但还存在阻塞/失败情况，先结束当前轮
        decision = RouteDecision(
            next_node="finalize",
            reason="当前没有可执行任务，可能存在阻塞或失败任务，先进入最终汇总阶段。",
            selected_task_id=None,
        )
        state.last_route = decision
        return decision

    async def review(self, state: AgentState) -> RouteDecision:
        """ 在某个 worker 执行之后，对当前状态进行复查并决定下一步动作 """
        with tracer.start_as_current_span("supervisor.review") as span:
            span.set_attribute("session_id", state.session_id)

            # 调用原本的复查逻辑
            decision = await self._review_core(state)

            # 记录决策结果
            span.set_attribute("next_node", decision.next_node)
            span.set_attribute("reason", decision.reason)

            log_agent_step(
                agent_name="supervisor",
                state=state,
                output_summary=f"复查后决定路由至: {decision.next_node}。原因: {decision.reason}",
                success=True
            )
            return decision

    async def _review_core(self, state: AgentState) -> RouteDecision:
        active_task = self._get_active_task(state)

        # 1. 如果当前状态显式要求重试
        if state.need_retry and active_task is not None:
            if active_task.retry_count < active_task.max_retries:
                active_task.retry_count += 1
                active_task.status = TaskStatus.PENDING

                decision = self._route_by_task(
                    active_task,
                    reason=f"任务需要重试，当前第 {active_task.retry_count} 次重试。",
                )
                state.current_stage = decision.next_node
                state.last_route = decision
                return decision

            # 超过重试上限，标记失败
            active_task.status = TaskStatus.FAILED
            if active_task.task_id not in state.failed_task_ids:
                state.failed_task_ids.append(active_task.task_id)

            state.need_retry = False

        # 2. 如果分析结果显示缺失信息，优先补 research
        missing_research_task = self._create_followup_research_task_if_needed(state)
        if missing_research_task is not None:
            state.tasks.append(missing_research_task)
            decision = RouteDecision(
                next_node="researcher",
                reason="分析结果显示仍缺少信息，追加补充检索任务。",
                selected_task_id=missing_research_task.task_id,
            )
            state.active_task_id = missing_research_task.task_id
            state.current_stage = decision.next_node
            state.last_route = decision
            return decision

        # 3. 如果所有任务完成，进入 finalize
        if self._all_tasks_finished(state):
            decision = RouteDecision(
                next_node="finalize",
                reason="复查后确认所有任务均已完成。",
                selected_task_id=None,
            )
            state.last_route = decision
            return decision

        # 4. 否则继续正常 route
        return await self.route(state)

    def _route_by_task(self, task: TaskItem, *, reason: str) -> RouteDecision:
        """
        根据任务类型映射到具体节点。
        """
        node_map = {
            TaskType.RESEARCH: "researcher",
            TaskType.ANALYSIS: "analyst",
            TaskType.TOOL: "executor",
            TaskType.ANSWER: "finalize",
            TaskType.PLAN: "planner",
        }

        next_node = node_map.get(task.task_type, "finalize")
        return RouteDecision(
            next_node=next_node,
            reason=reason,
            selected_task_id=task.task_id,
        )

    def _get_running_task(self, state: AgentState) -> TaskItem | None:
        """
        获取当前 RUNNING 状态的任务。
        """
        for task in state.tasks:
            if task.status == TaskStatus.RUNNING:
                return task
        return None

    def _get_active_task(self, state: AgentState) -> TaskItem | None:
        """
        根据 active_task_id 获取当前激活任务。
        """
        if not state.active_task_id:
            return None

        for task in state.tasks:
            if task.task_id == state.active_task_id:
                return task
        return None

    def _pick_next_task(self, state: AgentState) -> TaskItem | None:
        """
        从所有任务中选出一个最适合执行的待执行任务。
        规则：
        1. 必须是 PENDING
        2. 依赖全部满足
        3. 按 priority 升序选
        """
        candidates: list[TaskItem] = []

        for task in state.tasks:
            if task.status != TaskStatus.PENDING:
                continue
            if not self._dependencies_satisfied(task, state):
                continue
            candidates.append(task)

        if not candidates:
            return None

        candidates.sort(key=lambda item: item.priority)
        return candidates[0]

    def _dependencies_satisfied(self, task: TaskItem, state: AgentState) -> bool:
        """
        判断任务依赖是否全部完成。
        """
        completed = set(state.completed_task_ids)
        return all(dep_id in completed for dep_id in task.depends_on)

    def _all_tasks_finished(self, state: AgentState) -> bool:
        """
        判断是否所有任务都已结束。
        这里把 DONE / FAILED / SKIPPED 都视为结束态。
        """
        if not state.tasks:
            return False

        finished_statuses = {
            TaskStatus.DONE,
            TaskStatus.FAILED,
            TaskStatus.SKIPPED,
        }
        return all(task.status in finished_statuses for task in state.tasks)

    def _create_followup_research_task_if_needed(self, state: AgentState) -> TaskItem | None:
        """
        如果分析结果中存在 missing_info，则自动补一个 research 任务。
        当前实现只补一个最需要的任务，避免无限膨胀。
        """
        for analysis in state.analysis_results.values():
            if not analysis.missing_info:
                continue

            missing = analysis.missing_info[0].strip()
            if not missing:
                continue

            # 避免重复创建同类补充任务
            for task in state.tasks:
                if task.task_type == TaskType.RESEARCH and missing in task.description:
                    return None

            return TaskItem(
                task_id=self._generate_followup_task_id(len(state.tasks) + 1),
                title="补充检索缺失信息",
                description=f"补充检索以下缺失信息：{missing}",
                task_type=TaskType.RESEARCH,
                status=TaskStatus.PENDING,
                priority=1,
            )

        return None

    @staticmethod
    def _generate_followup_task_id(index: int) -> str:
        """ 生成补充任务的简易 ID """
        return f"followup_task_{index}"