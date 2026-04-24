from __future__ import annotations

from abc import ABC, abstractmethod
from agent.mcp.schemas import ToolSpec, ToolResult

class BaseTool(ABC):
    """ 所有工具都遵守的基类接口 """
    @property
    @abstractmethod
    def spec(self) -> ToolSpec:
        """
        返回当前工具的元信息描述（ToolSpec）\n
        告诉系统这个工具的名称、功能和参数列表
        """
        raise NotImplementedError

    @abstractmethod
    async def run(self, arguments: dict) -> ToolResult:
        """
        执行一次工具调用，并返回统一格式的 ToolResult\n

        :param arguments: 本次工具调用的参数字典，例如：{"expression": "25 * (18 + 7)"}
        :return 返回统一的 ToolResult，供 Executor / Registry / Supervisor 使用
        """
        raise NotImplementedError

    def validate_arguments(self, arguments: dict[str, Any]) -> None:
        """
        对工具调用参数进行基础校验。当前第一版只做两类校验：\n
        1. 参数整体必须是 dict。2. ToolSpec 中标记为 required=True 的参数必须存在，且不能为 None。\n

        :param arguments: 工具调用的参数字典
        :raises TypeError: 当 arguments 不是 dict 时抛出
        :raises ValueError: 当缺少必填参数时抛出
        """
        # 先检查 arguments 的整体类型，保证后续逻辑是安全的。
        if not isinstance(arguments, dict):
            raise TypeError(
                f"工具参数必须是 dict，实际收到类型: {type(arguments).__name__}"
            )

        # 检查 spec 中定义的必填参数是否都已经传入。
        self._check_required_parameters(arguments)

    def _check_required_parameters(self, arguments: dict[str, Any]) -> None:
        """
        检查所有必填参数是否存在

        :param arguments: 本次工具调用的参数字典
        :raises ValueError: 当缺少任何一个必填参数时抛出
        """
        missing_required_params: list[str] = []

        # 遍历当前工具定义的所有参数说明。
        for param in self.spec.parameters:
            # 只检查被标记为 required 的参数。
            if not param.required:
                continue

            # 如果参数名不存在，或者参数值是 None，则视为缺失。
            if param.name not in arguments or arguments[param.name] is None:
                missing_required_params.append(param.name)

        # 如果存在缺失项，则抛出异常，让上层决定如何处理。
        if missing_required_params:
            missing_text = ", ".join(missing_required_params)
            raise ValueError(f"缺少必填参数: {missing_text}")

    def _get_parameter_spec_map(self) -> dict[str, ToolParameterSpec]:
        """
        将 ToolSpec.parameters 转成“参数名 -> 参数定义”的映射表\n
        让子类或后续扩展逻辑能快速按参数名查参数定义

        :return: 返回一个 dict，key 是参数名，value 是对应的 ToolParameterSpec
        """
        # 用字典推导式把参数列表转成映射表，便于 O(1) 查询。
        return {param.name: param for param in self.spec.parameters}