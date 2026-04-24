from __future__ import annotations

from typing import Any, Optional

from fastapi import FastAPI
from prometheus_client import make_asgi_app

# OpenTelemetry 核心库
from opentelemetry import trace, metrics
from opentelemetry.sdk.resources import Resource, SERVICE_NAME
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.jaeger.thrift import JaegerExporter

# OpenTelemetry 指标与 Prometheus 导出器
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.exporter.prometheus import PrometheusMetricReader

# 自动插桩库
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.redis import RedisInstrumentor

from agent.core.AgentState import AgentState

try:
    from langsmith import LangSmithClient
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False

# -------------------------------------------------------------------
# 1. 全局资源定义 (Resource)
# -------------------------------------------------------------------
# Resource 定义了“是谁在发数据”，这在微服务架构中极度重要
resource = Resource(attributes={
    SERVICE_NAME: "ema-os-core"
})

# -------------------------------------------------------------------
# 2. 链路追踪 (Tracing)
# -------------------------------------------------------------------
trace_provider = TracerProvider(resource=resource)  # opentelemetry 引擎实例
jaeger_exporter = JaegerExporter(agent_host_name="localhost", agent_port=6831)  # 配置 Jaeger
trace_provider.add_span_processor(BatchSpanProcessor(jaeger_exporter))  # 性能缓冲池，把零散的追踪数据打包成批次异步发送
trace.set_tracer_provider(trace_provider)

tracer = trace.get_tracer(__name__)

# -------------------------------------------------------------------
# 3. 指标监控 (Metrics) - Prometheus 配置
# -------------------------------------------------------------------
# 创建 Prometheus 读取器，并设置为全局 MeterProvider，在内存中维护一张实时更新的统计表
prometheus_reader = PrometheusMetricReader()
meter_provider = MeterProvider(resource=resource, metric_readers=[prometheus_reader])
metrics.set_meter_provider(meter_provider)

meter = metrics.get_meter(__name__)

# 定义具体的业务指标
# Token 消耗累加器
token_counter = meter.create_counter(
    "ema_os_llm_tokens_total",
    description="Total number of LLM tokens consumed",
)
# 缓存命中累加器
cache_hit_counter = meter.create_counter(
    "ema_os_cache_hits_total",
    description="Total number of semantic cache hits",
)

# -------------------------------------------------------------------
# 4. LangSmith 客户端
# -------------------------------------------------------------------
langsmith_client: Optional[Any] = None
if LANGSMITH_AVAILABLE:
    langsmith_client = LangSmithClient()

# -------------------------------------------------------------------
# 5. FastAPI 初始化与自动插桩
# -------------------------------------------------------------------
def setup_observability(app: FastAPI):
    """
    在 main.py 启动时调用此函数，启用 FastAPI 和 Redis 的自动插桩
    """
    # 1. 自动拦截并记录所有 FastAPI 的 HTTP 请求耗时与状态码
    FastAPIInstrumentor.instrument_app(app)

    # 2. 自动拦截并记录所有 Redis 操作耗时 (包括 Semantic Cache)
    RedisInstrumentor().instrument()

    # 3. 挂载 Prometheus 的 /metrics 路由，供 Grafana/Prometheus 抓取
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

# -------------------------------------------------------------------
# 6. 业务埋点逻辑 (双路日志 + 指标统计)
#    这是对外暴露给业务代码的唯一入口
# -------------------------------------------------------------------
def log_agent_step(
        agent_name: str,
        state: AgentState,
        output_summary: str = "",
        success: bool = True,
        error_message: str | None = None,
        tokens_used: int = 0,  # 新增：收集 Token 消耗
        cache_hit: bool = False  # 新增：收集缓存命中情况
):
    """
    综合记录 Agent 执行步骤：Trace + Metrics + LangSmith
    """
    # 1. 记录业务指标 (Metrics -> Prometheus)
    if tokens_used > 0:
        token_counter.add(tokens_used, {"agent": agent_name, "model": "vllm-local"})
    if cache_hit:
        cache_hit_counter.add(1, {"agent": agent_name})

    # 2. 记录链路 (Tracing -> Jaeger)
    with tracer.start_as_current_span(f"{agent_name}_step") as span:
        span.set_attribute("session_id", state.session_id)
        span.set_attribute("task_id", state.active_task_id or "none")
        span.set_attribute("success", success)
        if error_message:
            span.set_attribute("error_message", error_message)

    # 3. 记录逻辑思维链 (LangSmith)
    if LANGSMITH_AVAILABLE and langsmith_client:
        try:
            langsmith_client.log_step(
                agent_name=agent_name,
                session_id=state.session_id,
                step_count=state.step_count,
                prompt_summary=str(state.user_query),
                output_summary=output_summary
            )
        except Exception as e:
            pass  # 避免监控阻断主业务