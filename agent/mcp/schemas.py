from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

@dataclass(slots=True)
class ToolParameterSpec:
    """ 一个工具参数的描述 """
    name: str
    type: str
    description: str = ""
    required: bool = False
    default: Any = None

@dataclass(slots=True)
class ToolSpec:
    """ 一个工具的描述 """
    name: str
    description: str
    parameters: list[ToolParameterSpec] = field(default_factory=list)

@dataclass(slots=True)
class ToolCall:
    """ 一次工具调用的调用对象和参数列表 """
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)

@dataclass(slots=True)
class ToolResult:
    """ 一次工具调用的结果：工具名、是否成功、输出、错误信息 """
    tool_name: str
    success: bool
    output: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None