from __future__ import annotations

from agent.core.AgentState import AgentState, TaskStatus
from agent.workers.analyst import AnalysisAgent
from agent.core.planner import Planner
from agent.workers.researcher import ResearchAgent
from agent.core.supervisor import Supervisor
from agent.mcp.registry import ToolRegistry

import pytest
from agent.multi_agent_system import MultiAgentSystem
from rag.reranker import RerankResult
from rag.retriever.RetrievedChunk import RetrievedChunk

class FakeLLM1:
    """ 一个最小可用的 FakeLLM """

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

        # 给 Planner 用的固定输出
        return """
        {
          "goal": "分析多智能体系统中 planner 和 supervisor 的职责差异",
          "strategy": "decompose_and_analyze",
          "reasoning": "先检索背景知识，再分析总结，最后生成答复。",
          "tasks": [
            {
              "title": "检索 planner 和 supervisor 的相关信息",
              "description": "检索多智能体系统中 planner 和 supervisor 的职责、边界和协作方式",
              "task_type": "research",
              "depends_on": [],
              "priority": 1
            },
            {
              "title": "分析 planner 和 supervisor 的差异",
              "description": "基于检索结果总结两者的职责区别、协作关系和适用场景",
              "task_type": "analysis",
              "depends_on": ["task_1"],
              "priority": 2
            },
            {
              "title": "生成最终答复",
              "description": "结合研究和分析结果，输出最终回答",
              "task_type": "answer",
              "depends_on": ["task_2"],
              "priority": 3
            }
          ]
        }
        """.strip()
class FakeLLM2:
    """ 一个最小可用的 FakeLLM """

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
        # 给 Analyst 用的固定输出
        return """
               {
                 "summary": "Planner 负责把复杂目标拆成可执行任务，Supervisor 负责根据任务状态和结果动态调度各个 worker。",
                 "key_points": [
                   "Planner 更关注任务拆解与执行蓝图生成",
                   "Supervisor 更关注运行时路由、重试和收敛控制",
                   "两者可以协作：先规划，再由监督者调度执行"
                 ],
                 "missing_info": [],
                 "confidence": 0.92
               }
               """.strip()
class FakeRAG:
    """ 一个最小可用的 FakeRAG： """

    def __init__(self) -> None:
        self.initialized = False
        self.run_calls = []

    async def init(self) -> None:
        self.initialized = True

    async def run(
        self,
        query: str,
        *,
        enable_query_transform: bool = True,
        top_k: int = 5,
    ) -> RerankResult:
        self.run_calls.append(
            {
                "query": query,
                "enable_query_transform": enable_query_transform,
                "top_k": top_k,
            }
        )

        chunks = [
            RetrievedChunk(
                chunk_id="chunk_1",
                text="Planner 通常负责把复杂目标拆解为多个具备依赖关系的子任务。",
                score=0.95,
                source="reranked",
                metadata={"source_file": "fake_doc_1.md"},
                raw={},
            ),
            RetrievedChunk(
                chunk_id="chunk_2",
                text="Supervisor 通常负责根据任务执行状态进行路由、重试和最终收敛控制。",
                score=0.91,
                source="reranked",
                metadata={"source_file": "fake_doc_2.md"},
                raw={},
            ),
        ]

        return RerankResult(
            query=query,
            candidates=chunks,
            reranked_results=chunks[:top_k],
        )

@pytest.mark.asyncio
async def test_research_then_analysis_then_finalize_happy_path():
    """
    最基本主链路测试：Planner -> Researcher -> Analyst -> Finalize
    """

    # 准备 fake 依赖
    fake_llm1 = FakeLLM1()
    fake_llm2 = FakeLLM2()
    fake_rag = FakeRAG()
    registry = ToolRegistry()  # 当前这条主链不需要注册任何 tool

    planner = Planner(
        llm_client=fake_llm1,
        registry=registry,
    )
    supervisor = Supervisor()
    researcher = ResearchAgent(
        rag=fake_rag,
        default_top_k=5,
        enable_query_transform=False,
    )
    analyst = AnalysisAgent(
        llm_client=fake_llm2,
    )

    # 2. 构建系统
    system = MultiAgentSystem(
        llm_client=fake_llm1,
        planner=planner,
        supervisor=supervisor,
        researcher=researcher,
        analyst=analyst,
        registry=registry,
        max_steps=20,
    )
    await system.init()

    # 3. 执行主链路
    state: AgentState = await system.run(
        "请分析多智能体系统中 planner 和 supervisor 的职责差异"
    )

    print(state.plan)
    print(state.tasks)
    print(state.research_results)
    print(state.analysis_results)
    print(state.final_answer)

    # 4. 断言：整体执行结果
    assert isinstance(state, AgentState)
    assert state.plan is not None
    assert len(state.tasks) == 3
    assert state.final_answer is not None
    assert state.final_answer.strip() != ""

    # 5. 断言：FakeRAG 被调用，research 结果写回成功
    assert fake_rag.initialized is True
    assert len(fake_rag.run_calls) == 1

    assert len(state.research_results) == 1
    research_result = next(iter(state.research_results.values()))
    assert research_result.task_id is not None
    assert len(research_result.evidences) == 2
    assert "检索到" in research_result.summary or research_result.summary != ""

    # 6. 断言：analysis 结果写回成功
    assert len(state.analysis_results) == 1
    analysis_note = next(iter(state.analysis_results.values()))
    assert analysis_note.summary != ""
    assert len(analysis_note.key_points) >= 2
    assert analysis_note.missing_info == []
    assert analysis_note.confidence > 0

    # 7. 断言：任务状态正确流转
    assert len(state.completed_task_ids) >= 2

    research_tasks = [task for task in state.tasks if task.task_type == "research"]
    analysis_tasks = [task for task in state.tasks if task.task_type == "analysis"]
    answer_tasks = [task for task in state.tasks if task.task_type == "answer"]

    assert len(research_tasks) == 1
    assert len(analysis_tasks) == 1
    assert len(answer_tasks) == 1

    assert research_tasks[0].status == TaskStatus.DONE
    assert analysis_tasks[0].status == TaskStatus.DONE

    # answer 任务在你当前图里通常不会经过某个独立 worker 执行，
    # 而是由 Supervisor 路由到 finalize 直接生成最终答案。
    # 因此这里只要求最终答案存在，不强行要求 answer task == DONE。
    assert state.final_answer.strip() != ""

    # 8. 断言：最终答案应优先来自 analysis 汇总
    final_answer = system.get_final_answer(state)
    assert "Planner" in final_answer or "planner" in final_answer
    assert "Supervisor" in final_answer or "supervisor" in final_answer

    # 9. 断言：系统没有进入错误/重试状态
    assert state.need_retry is False
    assert state.error_message in (None, "")