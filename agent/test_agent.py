import asyncio

from agent.core.AgentState import AgentState, TaskItem, TaskType
from agent.mcp.registry import ToolRegistry
from agent.mcp.tools.calculator_tool import CalculatorTool
from agent.workers.executor import ExecutionAgent

async def main():
    registry = ToolRegistry()
    registry.register(CalculatorTool())

    executor = ExecutionAgent(registry=registry)

    state = AgentState(
        session_id="test-session",
        user_query="帮我算一下表达式结果"
    )

    task = TaskItem(
        task_id="task_1",
        title="计算表达式",
        description="调用计算器工具计算结果",
        task_type=TaskType.TOOL,
        tool_name="calculator",
        tool_arguments={"expression": "25 * (18 + 7)"},
    )

    result = await executor.run(state, task)

    print(result)
    print(state.tool_results)
    print(task.status)

asyncio.run(main())