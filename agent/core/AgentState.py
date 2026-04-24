from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from rag.reranker import RerankResult
from rag.retriever.RetrievedChunk import RetrievedChunk


@dataclass(slots=True)
class Message:
    """
    对话信息
    Attributes:
        role: 角色标识
        content: 文本内容
        name: (可选) 发送者的具体名字，在多 Agent 环境中非常关键
        timestamp: （可选）时间戳
    """
    role: str
    content: str
    name: str | None = None
    timestamp: float | None = None

class TaskStatus(str, Enum):
    """ 任务状态枚举 """
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"

class TaskType:
    """ 任务类型枚举 """
    PLAN = "plan"
    RESEARCH = "research"
    ANALYSIS = "analysis"
    TOOL = "tools"
    ANSWER = "answer"

@dataclass(slots=True)
class TaskItem:
    """
    子任务对象\n

    Attributes:
        task_id: 唯一标识
        title: 简短标题
        description: 具体任务描述
        task_type: research / analysis / tools / answer
        status: 当前状态
        assignee: 交给哪个 Agent
        depends_on: 依赖哪些前置任务
        priority: 优先级
        retry_count: 当前已经重试几次
        max_retries: 最大重试次数
        notes: 给 Supervisor 留的额外备注
        tool_name: 要调用的 tools
        tool_arguments: 传给 tools 的标准化参数
        tool_call_raw: 保留 Planner 原始输出里的整段 JSON，方便调试和追踪
    """
    task_id: str
    title: str
    description: str
    task_type: TaskType
    status: TaskStatus = TaskStatus.PENDING
    assignee: str | None = None
    depends_on: list[str] = field(default_factory=list)
    priority: int = 0
    retry_count: int = 0
    max_retries: int = 2
    notes: str = ""
    tool_name: str | None = None
    tool_arguments: dict[str, Any] = field(default_factory=dict)
    tool_call_raw: dict[str, Any] = field(default_factory=dict)

@dataclass(slots=True)
class PlanResult:
    """
    Planner 的输出结果
    Attributes:
        goal: 从 user_query 中提取出的最终全局目标
        strategy: 达成目标的高层级策略
        reasoning: Planner 做出这种任务拆解的思维链
        tasks: Planner 拆解出的 TaskItem 列表
    """
    goal: str
    strategy: str
    reasoning: str = ""
    tasks: list[TaskItem] = field(default_factory=list)

@dataclass(slots=True)
class RouteDecision:
    """
    Supervisor 输出的路由决策
    Attributes:
        next_node: 下一个要流转到的图节点名称
        reason: Supervisor 决定走向这个节点的理由
        selected_task_id: 指派给下一个节点的具体任务 ID
    """
    next_node: str
    reason: str
    selected_task_id: str | None = None

@dataclass(slots=True)
class EvidenceItem:
    """
    一条证据，实际是对召回结果 RetrievedChunk 的轻包装
    Attributes:
        evidence_id: 唯一标识
        task_id: 这条证据是为哪个特定研究任务召回的
        chunk: 实际挂载的召回文本块（RetrievedChunk）
    """
    evidence_id: str
    task_id: str
    chunk: RetrievedChunk

@dataclass(slots=True)
class ResearchResult:
    """
    Researcher 的输出
    Attributes:
        task_id: 对应哪个 research task
        query_used: 最终用了哪些检索 query
        evidences: 结构化证据列表
        rag_result: 原始 RAG 输出，便于调试
        summary: 对本轮检索结果的简短总结
    """
    task_id: str
    query_used: list[str] = field(default_factory=list)
    evidences: list[EvidenceItem] = field(default_factory=list)
    rag_result: RerankResult | None = None
    summary: str = ""

@dataclass(slots=True)
class AnalysisNote:
    """
    Analyst 节点输出
    Attributes:
        summary: 该分析任务的主结论
        key_points: 关键论点
        missing_info: 还缺什么
        confidence: 当前分析可信度
    """
    task_id: str
    summary: str
    key_points: list[str] = field(default_factory=list)
    missing_info: list[str] = field(default_factory=list)
    confidence: float = 0.0

@dataclass(slots=True)
class ToolExecutionResult:
    """
    Executor 节点输出
    Attributes:
        task_id: 关联的任务 ID
        tool_name: 被调用的工具名称
        success: 执行是否成功
        input_payload: 工具的输入参数
        output_payload: 工具的原始返回数据
    """
    task_id: str
    tool_name: str
    success: bool
    input_payload: dict[str, Any] = field(default_factory=dict)
    output_payload: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None

@dataclass(slots=True)
class AgentState:
    """
    全局共享状态
    Attributes:
        session_id: 会话的唯一标识
        user_query: 用户输入的原始问题
        messages: 全局对话轨迹，记录系统和用户的交互历史
        intent: 意图识别结果
        current_stage: 宏观阶段标识
        plan: 规划阶段生成的 PlanResult，作为整个执行过程的蓝图
        tasks: 全局任务池，包含了所有要执行的 TaskItem。
        active_task_id: 当前正在执行的任务 ID
        completed_task_ids: 已完成任务的白名单
        failed_task_ids: 失败任务的黑名单
        research_results: 存放 Researcher 针对所有任务的检索结果（包含 RAG 的召回内容）
        analysis_results: 存放 Analyst Agent 提炼的分析笔记
        tool_results: 存放 Executor 调用外部工具的原始返回
        last_route: 记录上一次的路由决策，防止死循环，或者用于在断点后恢复状态
        step_count: 该任务已经进行了多少步，任务每经过 Supervisor 流转一次，步数加一
        final_answer: 返回给用户的最终回答
        need_retry: 重试标志位。如果某个关键节点崩溃，或者生成的结果没通过审查，设置为 True，图逻辑会退回前面的节点
        error_message: 记录导致 need_retry 的具体报错信息
    """
    # 基础上下文
    session_id: str
    user_query: str
    trace_id: str = ""
    request_id: str = ""
    messages: list[Message] = field(default_factory=list)

    # 流程控制与意图
    intent: str = ""
    current_stage: str = "supervisor"

    # 任务管理队列
    plan: PlanResult | None = None
    tasks: list[TaskItem] = field(default_factory=list)
    active_task_id: str | None = None
    completed_task_ids: list[str] = field(default_factory=list)
    failed_task_ids: list[str] = field(default_factory=list)

    # 子节点结果聚合
    research_results: dict[str, ResearchResult] = field(default_factory=dict)
    analysis_results: dict[str, AnalysisNote] = field(default_factory=dict)
    tool_results: dict[str, ToolExecutionResult] = field(default_factory=dict)

    # 状态机流转控制
    last_route: RouteDecision | None = None
    step_count: int = 0
    final_answer: str | None = None
    need_retry: bool = False
    error_message: str | None = None
