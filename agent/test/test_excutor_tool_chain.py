import pytest

from agents.AgentState import AgentState, TaskStatus, TaskType
from agents.analyst import AnalysisAgent
from agents.executor import ExecutionAgent
from agents.multi_agent_system import MultiAgentSystem
from agents.planner import Planner
from agents.researcher import ResearchAgent
from agents.supervisor import Supervisor
from mcp.registry import ToolRegistry
from mcp.tools.calculator_tool import CalculatorTool
from rag.reranker import RerankResult


class FakeLLMForToolChain:
    """
    一个最小可用的 FakeLLM：

    - 第一次 generate() 给 Planner 返回 tools -> answer 计划
    - 如果后续意外进了 Analyst，也给一个保底 JSON，避免炸测试
    """

    def __init__(self) -> None:
        self.generate_calls = []

    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float | None = None,
        **kwargs,
    ) -> str:
        self.generate_calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "temperature": temperature,
            }
        )

        system_prompt = system_prompt or ""

        if "任务规划器" in system_prompt:
            return """
            {
              "goal": "计算预算总额并给出最终结果",
              "strategy": "tool_first",
              "reasoning": "该问题本质上是一个明确的数学计算问题，优先调用计算器工具。",
              "tasks": [
                {
                  "title": "调用计算器计算预算",
                  "description": "调用计算器工具计算预算总额",
                  "task_type": "tools",
                  "depends_on": [],
                  "priority": 1,
                  "tool_name": "calculator",
                  "tool_arguments": {
                    "expression": "(1200 + 350 + 89) * 0.95"
                  }
                },
                {
                  "title": "生成最终答复",
                  "description": "根据工具执行结果给出最终答复",
                  "task_type": "answer",
                  "depends_on": ["task_1"],
                  "priority": 2
                }
              ]
            }
            """.strip()

        # 保底，理论上这条测试不会走 analyst
        return """
        {
          "summary": "无分析任务",
          "key_points": [],
          "missing_info": [],
          "confidence": 1.0
        }
        """.strip()


class FakeRAGNoop:
    """
    这条工具链测试里本来不该调用 RAG。
    如果被调用，直接让测试失败，更容易发现路由错误。
    """

    async def init(self) -> None:
        return None

    async def run(
        self,
        query: str,
        *,
        enable_query_transform: bool = True,
        top_k: int = 5,
    ) -> RerankResult:
        raise AssertionError("这条工具链测试不应该调用 ResearchAgent / RAG。")


@pytest.mark.asyncio
async def test_planner_supervisor_executor_tool_registry_tool_happy_path():
    """
    工具主链测试：
    Planner -> Supervisor -> Executor -> ToolRegistry -> CalculatorTool -> Finalize
    """
    # ------------------------------------------------------------------
    # 1. 准备 fake 依赖和真实 tool registry
    # ------------------------------------------------------------------
    fake_llm = FakeLLMForToolChain()
    fake_rag = FakeRAGNoop()

    registry = ToolRegistry()
    registry.register(CalculatorTool())

    planner = Planner(
        llm_client=fake_llm,
        registry=registry,
    )
    supervisor = Supervisor()
    researcher = ResearchAgent(
        rag=fake_rag,
        default_top_k=5,
        enable_query_transform=False,
    )
    analyst = AnalysisAgent(
        llm_client=fake_llm,
    )
    executor = ExecutionAgent(
        registry=registry,
    )

    system = MultiAgentSystem(
        llm_client=fake_llm,
        planner=planner,
        supervisor=supervisor,
        researcher=researcher,
        analyst=analyst,
        executor=executor,
        registry=registry,
        max_steps=20,
    )
    await system.init()

    # ------------------------------------------------------------------
    # 2. 执行主链
    # ------------------------------------------------------------------
    state: AgentState = await system.run("帮我计算预算总额：(1200 + 350 + 89) * 0.95")

    # ------------------------------------------------------------------
    # 3. 基本断言：state / plan / final_answer
    # ------------------------------------------------------------------
    assert isinstance(state, AgentState)
    assert state.plan is not None
    assert len(state.tasks) == 2
    assert state.final_answer is not None
    assert state.final_answer.strip() != ""

    # ------------------------------------------------------------------
    # 4. 断言：任务结构正确
    # ------------------------------------------------------------------
    tool_tasks = [task for task in state.tasks if task.task_type == TaskType.TOOL]
    answer_tasks = [task for task in state.tasks if task.task_type == TaskType.ANSWER]

    assert len(tool_tasks) == 1
    assert len(answer_tasks) == 1

    tool_task = tool_tasks[0]
    answer_task = answer_tasks[0]

    assert tool_task.tool_name == "calculator"
    assert tool_task.tool_arguments == {"expression": "(1200 + 350 + 89) * 0.95"}
    assert tool_task.task_id in answer_task.depends_on

    # ------------------------------------------------------------------
    # 5. 断言：工具任务被成功执行
    # ------------------------------------------------------------------
    assert tool_task.status == TaskStatus.DONE
    assert tool_task.task_id in state.completed_task_ids

    assert len(state.tool_results) == 1
    execution_result = state.tool_results[tool_task.task_id]

    assert execution_result.task_id == tool_task.task_id
    assert execution_result.tool_name == "calculator"
    assert execution_result.success is True
    assert execution_result.input_payload == {"expression": "(1200 + 350 + 89) * 0.95"}

    # (1200 + 350 + 89) * 0.95 = 1557.55
    assert execution_result.output_payload["expression"] == "(1200 + 350 + 89) * 0.95"
    assert execution_result.output_payload["result"] == pytest.approx(1557.55)

    # ------------------------------------------------------------------
    # 6. 断言：没有误走 research / analysis 链路
    # ------------------------------------------------------------------
    assert len(state.research_results) == 0
    assert len(state.analysis_results) == 0

    # ------------------------------------------------------------------
    # 7. 断言：最终答案已生成
    # ------------------------------------------------------------------
    final_answer = system.get_final_answer(state)
    assert final_answer.strip() != ""

    # 由于当前 finalize 默认是“优先 analysis，其次 research，其次 plan”的降级逻辑，
    # 这条工具链测试下，最终答案大概率会退化为 plan 信息或汇总信息。
    # 所以这里只断言最终答案存在，不强绑某个具体措辞。

    # ------------------------------------------------------------------
    # 8. 断言：系统无错误、无重试
    # ------------------------------------------------------------------
    assert state.need_retry is False
    assert state.error_message in (None, "")

    # ------------------------------------------------------------------
    # 9. 断言：LLM 至少被调用过一次（Planner）
    # ------------------------------------------------------------------
    assert len(fake_llm.generate_calls) >= 1