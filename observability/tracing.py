from __future__ import annotations
import time
from typing import Any, Optional
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.jaeger.thrift import JaegerExporter
from agent.core.AgentState import AgentState
try:
    from langsmith import LangSmithClient
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False

# -------------------------------------------------------------------
# OpenTelemetry / Jaeger 初始化
# -------------------------------------------------------------------
# 初始化全局追踪基座，后续代码中产生的所有追踪数据都交由这个 provider 来管理
provider = TracerProvider()     # 创建一个 OpenTelemetry 追踪系统的实例
trace.set_tracer_provider(provider)     # 将其注册为当前 Python 进程的全局默认追踪器

# 配置数据终点，将数据通过 Thrift 协议发送给部署在本地端口 6831 的 Jaeger Agent
jaeger_exporter = JaegerExporter(
    agent_host_name="localhost",
    agent_port=6831,
)

# 配置异步批量处理器
# 出于性能考虑，系统不会每产生一条监控数据就发起一次网络请求
# 而是使用 BatchSpanProcessor 将数据暂存起来，打包成批次后再异步发送给 Jaeger
span_processor = BatchSpanProcessor(jaeger_exporter)
provider.add_span_processor(span_processor)

# 通过全局基座获取一个名为当前模块名（__name__）的具体追踪器实例
tracer = trace.get_tracer(__name__)

# -------------------------------------------------------------------
# LangSmith 客户端初始化
# -------------------------------------------------------------------
langsmith_client: Optional[Any] = None
if LANGSMITH_AVAILABLE:
    langsmith_client = LangSmithClient(api_key="YOUR_API_KEY")  # 替换为真实 key

# -------------------------------------------------------------------
# 工具函数：在 Agent 节点中记录埋点
# -------------------------------------------------------------------
def start_span(agent_name: str, state: AgentState, step_name: str):
    """
    开启一个 span，用于记录 Agent 执行某一步
    """
    span = tracer.start_span(f"{agent_name}:{step_name}")
    span.set_attribute("session_id", state.session_id)
    span.set_attribute("current_stage", state.current_stage)
    span.set_attribute("active_task_id", state.active_task_id or "")
    span.set_attribute("step_count", state.step_count)
    span.set_attribute("user_query_length", len(state.user_query))
    return span

def end_span(span, success: bool = True, error_message: str | None = None):
    """
    结束 span，并可标记是否成功
    """
    if not span:
        return
    span.set_attribute("success", success)
    if error_message:
        span.set_attribute("error_message", error_message)
    span.end()

def log_agent_step(
    agent_name: str,
    state: AgentState,
    output_summary: str = "",
    success: bool = True,
    error_message: str | None = None,
    step_name: str = "agent_step",
):
    """
    双路日志记录，综合记录 Agent 执行步骤：
    - OpenTelemetry span - Jaeger 看宏观状态和程序性能
    - LangSmith 链路记录  - LangSmith 看智能体运作逻辑
    """
    # 1. 使用 with 上下文管理器开启一个 OpenTelemetry Span，记录耗时和状态
    with tracer.start_as_current_span(f"{agent_name}:{step_name}") as span:
        span.set_attribute("session_id", state.session_id)
        span.set_attribute("active_task_id", state.active_task_id or "")
        span.set_attribute("current_stage", state.current_stage)
        span.set_attribute("step_count", state.step_count)
        span.set_attribute("success", success)
        if error_message:
            span.set_attribute("error_message", error_message)
        span.set_attribute("output_summary_length", len(output_summary))

    # 2. LangSmith 埋点
    if LANGSMITH_AVAILABLE and langsmith_client:
        try:
            langsmith_client.log_step(
                agent_name=agent_name,
                session_id=state.session_id,
                step_count=state.step_count,
                prompt_summary=str(state.user_query),
                output_summary=output_summary,
                metadata={
                    "current_stage": state.current_stage,
                    "active_task_id": state.active_task_id,
                },
            )
        except Exception as e:
            # 不影响主流程
            span.set_attribute("langsmith_error", str(e))

# -------------------------------------------------------------------
# 示例用法
# -------------------------------------------------------------------
if __name__ == "__main__":
    # 这是一个独立测试示例
    class DummyState:
        session_id = "sess_123"
        user_query = "查询多智能体系统 Supervisor 作用"
        current_stage = "researcher"
        active_task_id = "task_abc"
        step_count = 1

    state = DummyState()
    log_agent_step("researcher", state, output_summary="检索完成，得到5条证据")
    print("Tracing & LangSmith step logged.")