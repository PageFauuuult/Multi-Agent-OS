# observability/tracing_ord.py
from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import time
import traceback
import uuid
from contextlib import contextmanager, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

""" 该文件用于项目的链路追踪 """

logger = logging.getLogger("ema.tracing")


def _now_ms() -> int:
    return int(time.time() * 1000)

def _new_id(prefix: str) -> str:
    """ 生成一个 uuid """
    return f"{prefix}_{uuid.uuid4().hex[:16]}"

def text_digest(text: str, keep: int = 120) -> Dict[str, Any]:
    text = (text or "").strip()
    return {
        "len": len(text),
        "preview": text[:keep],
        "sha256_16": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
    }

@dataclass(slots=True)
class TraceContext:
    """
    追踪上下文，代表一次完整的用户请求。在一次请求的整个生命周期中，所有函数共享一份上下文
    Attributes:
        trace_id: 全局唯一的追踪 ID，用于把散落在各处的日志串联成一次完整的请求
        session_id: 会话 ID，通常用于绑定用户的某次对话 Session，方便后续按会话检索
        request_id: 请求 ID，通常来自 HTTP Header，用于和网关/Nginx的日志对齐
        sampled: 采样标志，如果为 False，表示这次追踪只在内存中，最后不落盘/不发送
        tags: Dict[str, Any] 全局标签，存一些整个请求过程中都要用到的自定义键值对，比如环境(env=prod)或租户ID
    """
    trace_id: str
    session_id: str = ""
    request_id: str = ""
    sampled: bool = True
    tags: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Span:
    """
    执行片段，代表追踪过程中的一个具体步骤或操作，多个 Span 组合在一起可以形成一棵调用树（瀑布图）
    Attributes:
        trace_id: 归属的追踪 ID，标明这个步骤属于哪一个 trace_id
        span_id: 当前这个步骤的唯一 ID
        parent_span_id: 父步骤的 ID，通过它能画出层级关系
        name: 步骤名称
        start_ms: 步骤开始的时间戳（毫秒）
        end_ms: 步骤结束的时间戳（毫秒）
        duration_ms: 步骤的总耗时（毫秒）(end_ms - start_ms)
        status: 步骤的状态，ok 或 error
        attrs: Dict[str, Any] 局部属性，针对这一步的具体参数
        events: List[Dict[str, Any]] 步骤内的事件/时间线，用于记录这一步执行过程中发生的关键小动作
        error_type: 错误类型，记录异常的类名
        error_message: 错误信息，记录具体的报错内容
        error_stack: 错误堆栈。记录完整的 traceback 栈信息
    """
    trace_id: str
    span_id: str
    parent_span_id: Optional[str]
    name: str
    start_ms: int
    end_ms: Optional[int] = None
    duration_ms: Optional[int] = None
    status: str = "ok"  # ok | error
    attrs: Dict[str, Any] = field(default_factory=dict)
    events: List[Dict[str, Any]] = field(default_factory=list)
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    error_stack: Optional[str] = None

    def finish(self, *, status: str = "ok", error: Exception | None = None) -> None:
        """ 当函数执行完毕或者抛出了异常被迫中断时，就会调用 finish() """
        # 记录结束并计算耗时
        self.end_ms = _now_ms()
        self.duration_ms = self.end_ms - self.start_ms
        # 定性状态
        self.status = status
        # 捕获异常
        if error is not None:
            self.status = "error"
            self.error_type = type(error).__name__
            self.error_message = str(error)
            self.error_stack = traceback.format_exc(limit=6)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attrs": self.attrs,
            "events": self.events,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "error_stack": self.error_stack,
        }

class TraceSink:
    """
    TraceSink 是一个基类，作为链路追踪系统的终点。Sink（接收器）是这类系统的专用名词
    当一个 Span 记录完毕后，在这里将其存储或发送
    所有子类必须实现 emit(span) 这个方法
    """
    def emit(self, span: Span) -> None:
        raise NotImplementedError

class JsonLogSink(TraceSink):
    """ 一个最简单的接收器，将 Span 序列化为 JSON 打印到控制台 """
    def emit(self, span: Span) -> None:
        """ 把 Span 转换成字典，序列化成 JSON 字符串，最后通过 Python 自带的 logger 打印到控制台 """
        # ensure_ascii=False 是为了保证日志里的中文不乱码
        logger.info(json.dumps(span.to_dict(), ensure_ascii=False))

# contextvars.ContextVar 是 Python3.7 引入的协程独立的上下文变量，在 asyncio 并发中必须用这个作为独立上下文
# 在传统的线程级并发里，contextvars.ContextVar 和 threading.local() 一样支持线程独立

# 存放当前请求的 TraceContext
_trace_ctx_var: contextvars.ContextVar[Optional[TraceContext]] = contextvars.ContextVar("trace_ctx", default=None)
# 存放当前请求的 Span 栈，栈顶是当前记录的最深处 Span
_span_stack_var: contextvars.ContextVar[List[Span]] = contextvars.ContextVar("span_stack", default=[])

class Tracer:
    """
    这个类用于项目的链路追踪
    """
    def __init__(self, sink: TraceSink | None = None) -> None:
        self._sink = sink or JsonLogSink()

    def start_trace(
            self,
            *,
            session_id: str = "",
            request_id: str = "",
            sampled: bool = True,
            tags: Dict[str, Any] | None = None
    ) -> TraceContext:
        """ 初始化该协程的全局上下文 """
        ctx = TraceContext(
            trace_id=_new_id("trace"),
            session_id=session_id,
            request_id=request_id,
            sampled=sampled,
            tags=tags or {},
        )
        _trace_ctx_var.set(ctx)     # 记录上下文
        _span_stack_var.set([])     # 初始化 Span 栈
        return ctx

    def get_trace(self) -> Optional[TraceContext]:
        """ 获取当前协程的上下文 """
        return _trace_ctx_var.get()

    def record_event(self, name: str, **attrs: Any) -> None:
        """ 在当前正在执行的步骤（Span）内部，记录一个瞬间发生的“里程碑”或“关键动作” """
        # 尝试从上下文栈中拿到当前上下文
        stack = _span_stack_var.get()
        if not stack:
            return
        # 获取栈顶 Span，并在 events 中插入新记录
        stack[-1].events.append({
            "ts_ms": _now_ms(), # 时间戳
            "name": name,       # 事件名称
            "attrs": attrs      # 具体的数据
        })

    @contextmanager # 上下文管理器注解用于启用 yield 功能
    def span(self, name: str, **attrs: Any):
        """ 利用 yield 机制包裹调用代码，自动处理 Span 的生命周期、记录、报错捕获以及层级嵌套 """
        # 获取协程上下文
        ctx = _trace_ctx_var.get()
        if ctx is None:
            ctx = self.start_trace()
        # 获取栈顶元素作为父元素
        stack = _span_stack_var.get()
        parent = stack[-1] if stack else None
        # 新建一个 Span
        sp = Span(
            trace_id=ctx.trace_id,
            span_id=_new_id("span"),
            parent_span_id=parent.span_id if parent else None,
            name=name,
            start_ms=_now_ms(),
            attrs={
                "session_id": ctx.session_id,
                "request_id": ctx.request_id,
                **ctx.tags,
                **attrs,
            },
        )
        # 这里压栈没有用 stack.append()，而是创建了一个新列表 [*stack, sp]
        # set() 会返回一个 token，在 contextvars 的机制里，这代表着一次状态变更的快照。
        # 拿着这个 token，稍后就可以严谨地把上下文状态恢复到此时此刻，哪怕中间协程调度再乱也不会串线。
        new_stack = [*stack, sp]
        token = _span_stack_var.set(new_stack)
        try:
            yield sp    # 控制权交还给业务代码

            sp.finish(status="ok")
        except Exception as e:
            # 如果业务代码抛出了异常，将错误信息录入 Span，然后执错误抛出（监控工具绝对不能吞掉业务异常）
            sp.finish(status="error", error=e)
            raise
        finally:
            # 无论业务代码如何，执行结束后要把当前 Span 从栈顶弹出
            _span_stack_var.reset(token)
            # 如果该 Span 被采样，执行 emit 函数持久化或发送
            if ctx.sampled:
                self._sink.emit(sp)

    @asynccontextmanager
    async def aspan(self, name: str, **attrs: Any):
        """ 利用 yield 机制包裹调用代码，自动处理 Span 的生命周期、记录、报错捕获以及层级嵌套 """
        with self.span(name, **attrs) as sp:
            yield sp