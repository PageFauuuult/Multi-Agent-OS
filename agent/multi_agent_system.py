from __future__ import annotations
import uuid
from typing import Any
from agent.core.AgentState import AgentState
from agent.workers.analyst import AnalysisAgent
from agent.workers.executor import ExecutionAgent
from agent.core.graph import build_multi_agent_graph
from agent.core.planner import Planner
from agent.workers.researcher import ResearchAgent
from agent.core.supervisor import Supervisor
from infra.llm_client import AsyncLLMClient
from agent.mcp.registry import ToolRegistry

from observability.observability import log_agent_step
from opentelemetry import trace

tracer = trace.get_tracer(__name__)

class MultiAgentSystem:
    """ 多智能体系统统一对外接口 """

    def __init__(
        self,
        *,
        llm_client: AsyncLLMClient | None = None,
        planner: Planner | None = None,
        supervisor: Supervisor | None = None,
        researcher: ResearchAgent | None = None,
        analyst: AnalysisAgent | None = None,
        executor: ExecutionAgent | None = None,
        registry: ToolRegistry | None = None,
        max_steps: int = 30,
        final_answer_builder: Any | None = None,
    ) -> None:
        """
        初始化统一入口对象
        :param max_steps: LangGraph 最大流转步数，防止死循环
        :param final_answer_builder: 可选，自定义最终答案拼装函数；如果不传，则使用 graph.py 默认逻辑
        """
        self._max_steps = max_steps
        self._final_answer_builder = final_answer_builder

        # 基础依赖：LLM 与 Tool Registry
        self._llm_client = llm_client or AsyncLLMClient.create_aliyun()
        self._registry = registry or ToolRegistry()

        # 2. 业务组件：优先使用外部注入；否则构造默认实现
        self._planner = planner or Planner(
            llm_client=self._llm_client,
            registry=self._registry,
        )
        self._supervisor = supervisor or Supervisor()
        self._researcher = researcher or ResearchAgent()
        self._analyst = analyst or AnalysisAgent(
            llm_client=self._llm_client,
        )
        self._executor = executor or ExecutionAgent(
            registry=self._registry,
        )

        # 3. 运行时对象：graph 在 init() 阶段懒构建
        self._graph = None
        self._initialized = False

    async def init(self) -> None:
        """
        初始化系统\n
        当前主要做两件事：1. 构建并编译 LangGraph 2. 标记系统已初始化
        """
        if self._initialized:
            return

        self._graph = build_multi_agent_graph(
            planner=self._planner,
            supervisor=self._supervisor,
            researcher=self._researcher,
            analyst=self._analyst,
            executor=self._executor,
            max_steps=self._max_steps,
            final_answer_builder=self._final_answer_builder,
        )
        self._initialized = True

    async def run(
            self,
            user_query: str,
            *,
            session_id: str | None = None,
            state: AgentState | None = None,
    ) -> AgentState:
        """
        执行一次第三阶段多智能体流程，并返回完整 AgentState\n

        使用方式有两种：\n
        1. 直接传 user_query，系统自动创建新的初始状态\n
        2. 外部传入已有 state，系统在该状态上继续执行

        :param user_query: 用户当前输入的问题
        :param session_id: 可选，会话 ID；如果不传则自动生成
        :param state: 可选，外部传入已有 AgentState 时使用
        :return 最终执行完成后的 AgentState
        """
        # 为了在顶层 Span 记录统一的 session_id，我们需要提前推断出正确的 ID
        active_session_id = session_id
        if not active_session_id and state and state.session_id:
            active_session_id = state.session_id
        if not active_session_id:
            active_session_id = self._generate_session_id()

        # 开启整个图执行的 Root Span
        with tracer.start_as_current_span("multi_agent_system.run") as span:
            span.set_attribute("session_id", active_session_id)
            span.set_attribute("user_query", user_query)

            try:
                # 调用核心流程
                result_state = await self._run_core(
                    user_query=user_query,
                    session_id=active_session_id,
                    state=state
                )

                # 提取系统级宏观指标
                span.set_attribute("success", True)
                span.set_attribute("total_steps", result_state.step_count)

                # 系统级双路埋点：记录最终工作流的完成情况和最终答案
                log_agent_step(
                    agent_name="system_facade",
                    state=result_state,
                    output_summary=f"工作流执行完毕，共执行 {result_state.step_count} 步。最终答案: {result_state.final_answer}",
                    success=True
                )
                return result_state

            except Exception as e:
                span.set_attribute("success", False)
                span.set_attribute("error_message", str(e))

                # 异常时也要发送系统级埋点
                err_state = state or AgentState(session_id=active_session_id, user_query=user_query)
                log_agent_step(
                    agent_name="system_facade",
                    state=err_state,
                    output_summary="工作流执行崩溃",
                    success=False,
                    error_message=str(e)
                )
                raise

    async def _run_core(
        self,
        user_query: str,
        *,
        session_id: str | None = None,
        state: AgentState | None = None,
    ) -> AgentState:
        # 先确保系统已初始化
        if not self._initialized:
            await self.init()

        # 参数保护：如果既没有传 state，也没有有效 user_query，则拒绝执行
        if state is None:
            query = (user_query or "").strip()
            if not query:
                raise ValueError("run() 需要提供非空的 user_query，或传入已有 state。")
            state = self._build_initial_state(
                user_query=query,
                session_id=session_id,
            )
        else:
            # 如果外部直接给了 state，则尽量以 state 中的信息为准
            # user_query 只在 state.user_query 为空时作为补充
            if not state.user_query.strip():
                query = (user_query or "").strip()
                if not query:
                    raise ValueError("传入的 state.user_query 为空，且 user_query 也为空。")
                state.user_query = query

            # 如果调用方没给 session_id，而 state 里本身已有 session_id，就直接沿用
            # 如果 state.session_id 也为空，则补一个
            if not state.session_id:
                state.session_id = session_id or self._generate_session_id()

        # 调用编译后的 LangGraph 执行整条链路
        result = await self._graph.ainvoke(state)

        # 某些 LangGraph 版本可能返回 dict，也可能返回状态对象本身。
        # 这里做一层兼容处理，统一转成 AgentState。
        if isinstance(result, AgentState):
            return result

        if isinstance(result, dict):
            return self._coerce_dict_to_state(result)

        raise TypeError(
            f"Graph 返回了不支持的结果类型：{type(result).__name__}"
        )

    def get_final_answer(self, state: AgentState) -> str:
        """ 便捷方法：从 AgentState 中提取最终答案 """
        if not isinstance(state, AgentState):
            raise TypeError(
                f"state 必须是 AgentState，实际收到: {type(state).__name__}"
            )

        return (state.final_answer or "").strip()

    # ------------------------------------------------------------------
    # 内部函数
    # ------------------------------------------------------------------
    def _build_initial_state(
        self,
        *,
        user_query: str,
        session_id: str | None = None,
    ) -> AgentState:
        """ 根据用户输入创建一份干净的初始 AgentState """
        return AgentState(
            session_id=session_id or self._generate_session_id(),
            user_query=user_query.strip(),
        )

    def _coerce_dict_to_state(self, data: dict[str, Any]) -> AgentState:
        """ 将 graph 返回的 dict 结果尽量恢复成 AgentState """
        if "session_id" not in data or "user_query" not in data:
            raise ValueError("无法将 graph 返回结果转换为 AgentState，缺少必要字段。")

        return AgentState(**data)

    @staticmethod
    def _generate_session_id() -> str:
        """ 生成会话 ID """
        return f"session_{uuid.uuid4().hex[:12]}"