from __future__ import annotations

from typing import Any

from agent.mcp.schemas import ToolCall, ToolResult, ToolSpec
from agent.mcp.tools.base import BaseTool

"""
作用：
    1. 统一管理所有可用工具
    2. 提供工具注册能力
    3. 提供按名称查找工具的能力
    4. 提供统一的工具调用入口
    5. 让 Executor 不直接依赖具体工具实现

    设计说明：
    - registry 内部维护一个“工具名 -> 工具实例”的映射表
    - 所有工具都必须继承 BaseTool
    - 所有工具都通过 spec.name 作为唯一标识
"""
class ToolRegistry:
    """ 工具注册和管理中心 """

    def __init__(self) -> None:
        # 用字典存放所有工具，key 是工具名，value 是工具实例
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """ 注册一个工具到注册中心 """
        # 先校验 tool 的类型，确保注册中心里只会出现合法工具对象
        if not isinstance(tool, BaseTool):
            raise TypeError(
                f"只能注册 BaseTool 子类实例，实际收到类型: {type(tool).__name__}"
            )

        # 通过工具的 spec 读取工具名
        name = tool.spec.name.strip()
        if not name:
            raise ValueError("工具名不能为空。")
        # 工具名必须唯一
        if name in self._tools:
            raise ValueError(f"工具已注册: {name}")

        # 注册到内部映射表中
        self._tools[name] = tool

    def unregister(self, tool_name: str) -> None:
        """ 从注册中心移除一个工具 """
        normalized_name = tool_name.strip() # 对工具名做基础清洗

        if normalized_name not in self._tools:
            raise KeyError(f"未找到工具: {normalized_name}")

        # 从内部字典中删除该工具
        del self._tools[normalized_name]

    def has_tool(self, tool_name: str) -> bool:
        """ 判断某个工具是否已经注册 """
        normalized_name = tool_name.strip()
        return normalized_name in self._tools

    def get_tool(self, tool_name: str) -> BaseTool:
        """ 按工具名获取工具实例 """
        normalized_name = tool_name.strip()

        if normalized_name not in self._tools:
            raise KeyError(f"未找到工具: {normalized_name}")

        # 返回工具实例
        return self._tools[normalized_name]

    def list_tool_specs(self) -> list[ToolSpec]:
        """ 返回当前已注册工具的说明书列表 """
        # 遍历所有工具实例，提取它们的 spec
        return [tool.spec for tool in self._tools.values()]

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> ToolResult:
        """ 按“工具名 + 参数列表”直接调用工具 """
        try:
            # 先根据工具名获取工具实例
            tool = self.get_tool(tool_name)

            # 调用具体工具的 run() 方法，执行实际逻辑
            return await tool.run(arguments)

        except Exception as e:
            # 如果 registry 层在查工具阶段就失败了，这里也统一返回 ToolResult，避免上层处理风格不一致
            return ToolResult(
                tool_name=tool_name,
                success=False,
                output={},
                error_message=str(e),
            )

    async def call(self, tool_call: ToolCall) -> ToolResult:
        """ 按 ToolCall 对象调用工具 """
        # 先校验传入对象类型是否正确
        if not isinstance(tool_call, ToolCall):
            raise TypeError(
                f"tool_call 必须是 ToolCall 类型，实际收到: {type(tool_call).__name__}"
            )

        # 复用 call_tool() 的主逻辑，避免重复代码。
        return await self.call_tool(
            tool_name=tool_call.tool_name,
            arguments=tool_call.arguments,
        )

    def render_tools_for_llm(self) -> str:
        """ 将当前所有已注册工具渲染成适合放入 LLM prompt 的文本 """
        # 先获取所有已注册工具的说明书
        tool_specs = self.list_tool_specs()
        if not tool_specs:
            return "当前系统没有可用工具。"

        lines: list[str] = []
        lines.append("当前系统可用工具如下：")
        lines.append("")

        for idx, spec in enumerate(tool_specs, start=1):
            # 工具标题行：编号 + 工具名
            lines.append(f"{idx}. {spec.name}")
            # 工具功能说明
            lines.append(f"   功能：{spec.description}")

            # 如果该工具没有参数，则显式写出“无参数”
            if not spec.parameters:
                lines.append("   参数：无")
                lines.append("")
                continue

            # 开始渲染参数列表
            lines.append("   参数：")
            for param in spec.parameters:
                # required / optional 标签，帮助 LLM 区分必填和选填参数
                required_text = "required" if param.required else "optional"

                # 默认值信息仅在有值时展示，减少噪音
                default_text = ""
                if param.default is not None:
                    default_text = f", default={param.default}"

                # 参数说明行
                lines.append(
                    f"   - {param.name} ({param.type}, {required_text}{default_text}): "
                    f"{param.description or '无描述'}"
                )

            lines.append("")

        return "\n".join(lines).strip()