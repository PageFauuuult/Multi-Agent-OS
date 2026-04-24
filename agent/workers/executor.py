from __future__ import annotations

from typing import Any

from agent.core.AgentState import AgentState, TaskItem, TaskStatus, TaskType, ToolExecutionResult
from agent.core.tools import mark_task_done, mark_task_failed
from agent.mcp.registry import ToolRegistry

from observability.observability import log_agent_step
from opentelemetry import trace

tracer = trace.get_tracer(__name__)

class ExecutionAgent:
    """
    Executor Worker\n
    1. 接收一个 tool 类型任务\n
    2. 从任务中读取 tool_name 和 tool_arguments\n
    3. 通过 ToolRegistry 调用对应工具\n
    4. 将返回结果写回 state.tool_results\n
    5. 根据执行结果更新任务状态
    """

    def __init__(
        self,
        registry: ToolRegistry,
    ) -> None:
        self._registry = registry

    async def run(self, state: AgentState, task: TaskItem) -> ToolExecutionResult:
        """ 执行一次 tool 类型任务 """
        # 尝试提前读取工具名，方便在报错前也记录进 span
        tool_name = getattr(task, "tool_name", "unknown")

        with tracer.start_as_current_span("executor.run") as span:
            span.set_attribute("session_id", state.session_id)
            span.set_attribute("task_id", task.task_id)
            span.set_attribute("tool_name", tool_name)

            try:
                # 调用核心业务逻辑
                result = await self._run_core(state, task)

                span.set_attribute("success", result.success)
                if not result.success:
                    span.set_attribute("error_message", result.error_message or "")

                log_agent_step(
                    agent_name="executor",
                    state=state,
                    output_summary=f"执行工具 [{result.tool_name}] 完毕。成功状态: {result.success}",
                    success=result.success,
                    error_message=result.error_message
                )
                return result

            except Exception as e:
                span.set_attribute("success", False)
                span.set_attribute("error_message", str(e))

                log_agent_step(
                    agent_name="executor",
                    state=state,
                    output_summary="",
                    success=False,
                    error_message=str(e)
                )
                raise

    async def _run_core(self, state: AgentState, task: TaskItem) -> ToolExecutionResult:
        # 先校验任务类型，确保 Executor 只处理 tool 任务。
        if task.task_type != TaskType.TOOL:
            raise ValueError(f"ExecutionAgent 只能处理 tool 任务，收到: {task.task_type}")

        task.status = TaskStatus.RUNNING   # 将任务状态改为 RUNNING
        task.assignee = "executor"   # 记录当前任务的执行人，便于调试和追踪
        state.active_task_id = task.task_id     # 将当前激活任务写回全局状态
        state.current_stage = "executor"    # 标记当前阶段为 executor

        try:
            tool_name = self._extract_tool_name(task)
            tool_arguments = self._extract_tool_arguments(task)

            # 通过 registry 统一调用工具
            tool_result = await self._registry.call_tool(
                tool_name=tool_name,
                arguments=tool_arguments,
            )

            # 将 ToolResult 转换成第三阶段状态机使用的 ToolExecutionResult
            execution_result = ToolExecutionResult(
                task_id=task.task_id,
                tool_name=tool_name,
                success=tool_result.success,
                input_payload=tool_arguments,
                output_payload=tool_result.output,
                error_message=tool_result.error_message,
            )

            # 把本次工具调用结果写入全局状态
            state.tool_results[task.task_id] = execution_result

            if tool_result.success:
                # 工具执行成功，标记任务完成
                mark_task_done(state, task)
            else:
                # 工具执行失败，写入错误信息并标记失败
                mark_task_failed(
                    state,
                    task,
                    tool_result.error_message or "工具执行失败，但未提供具体错误信息。",
                )

            return execution_result

        except Exception as e:
            # 如果 Executor 自己在参数提取、构造结果等过程中报错，这里统一把任务标记失败，并把错误写入状态
            mark_task_failed(state, task, str(e))
            raise

    def _extract_tool_name(self, task: TaskItem) -> str:
        """ 从 TaskItem 中提取工具名 """
        # 优先读取结构化字段 tool_name。
        tool_name = getattr(task, "tool_name", None)

        if not isinstance(tool_name, str):
            raise ValueError(f"任务 {task.task_id} 缺少合法的 tool_name。")

        tool_name = tool_name.strip()
        if not tool_name:
            raise ValueError(f"任务 {task.task_id} 的 tool_name 不能为空。")

        return tool_name

    def _extract_tool_arguments(self, task: TaskItem) -> dict[str, Any]:
        """ 从 TaskItem 中提取工具参数 """
        # 优先读取结构化字段 tool_arguments
        tool_arguments = getattr(task, "tool_arguments", None)

        # 如果没有传参数，则默认使用空字典
        if tool_arguments is None:
            return {}

        # 参数必须是 dict，因为 registry / tool.run 都按 dict 处理
        if not isinstance(tool_arguments, dict):
            raise ValueError(
                f"任务 {task.task_id} 的 tool_arguments 必须是 dict，"
                f"实际收到: {type(tool_arguments).__name__}"
            )

        return tool_arguments