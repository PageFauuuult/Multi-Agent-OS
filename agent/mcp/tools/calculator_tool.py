from __future__ import annotations

import ast
import operator
from typing import Any

from mcp.schemas import ToolParameterSpec, ToolResult, ToolSpec
from mcp.tools.base import BaseTool


class CalculatorTool(BaseTool):
    """
    一个简单的计算器工具。\n
    功能：接收一个数学表达式字符串；解析并计算表达式结果；以统一的 ToolResult 格式返回结果\n
    当前支持的运算：加法、减法、乘法、除法、取模、幂运算、一元正负号
    """

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="calculator",
            description="执行基础数学表达式计算。",
            parameters=[
                ToolParameterSpec(
                    name="expression",
                    type="string",
                    description="要计算的数学表达式，例如: 25 * (18 + 7)",
                    required=True,
                )
            ],
        )

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            # 调用基类提供的通用参数校验逻辑：
            self.validate_arguments(arguments)

            # 取出表达式参数
            expression = arguments.get("expression", "")
            if not isinstance(expression, str):
                raise TypeError("参数 expression 必须是字符串。")
            # 去掉前后空白，防止用户传入纯空格
            expression = expression.strip()
            if not expression:
                raise ValueError("参数 expression 不能为空。")

            # 执行安全计算
            result = self._safe_eval(expression)

            # 统一返回成功结果
            return ToolResult(
                tool_name=self.spec.name,
                success=True,
                output={
                    "expression": expression,
                    "result": result,
                },
                error_message=None,
            )

        except Exception as e:
            # 统一返回失败结果，而不是把异常直接抛给最上层。
            # 这样 Executor / Registry 更容易标准化处理失败情况。
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output={},
                error_message=str(e),
            )

    def _safe_eval(self, expression: str) -> float | int:
        """
        安全地计算一个数学表达式\n

        实现方式：\n
        - 先用 ast.parse() 把表达式解析成语法树\n
        - 再递归遍历语法树\n
        - 只允许白名单里的节点和运算符，遇到不允许的语法直接报错
        """
        # 使用 eval 模式解析表达式，得到 AST。
        tree = ast.parse(expression, mode="eval")

        # 对 AST 的根节点继续递归求值。
        return self._eval_node(tree.body)

    def _eval_node(self, node: ast.AST) -> float | int:
        """
        递归计算 AST 节点\n

        支持的节点类型：\n
        - ast.Constant：数字常量\n
        - ast.BinOp：二元运算，如 a + b\n
        - ast.UnaryOp：一元运算，如 -a\n
        """
        # 处理数字常量，例如 123、3.14
        if isinstance(node, ast.Constant):
            # 只允许 int 和 float
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"不支持的常量类型: {type(node.value).__name__}")

        # 处理二元运算，例如 a + b、a * b
        if isinstance(node, ast.BinOp):
            # 先递归计算左子树。
            left = self._eval_node(node.left)
            # 再递归计算右子树。
            right = self._eval_node(node.right)
            # 根据运算符类型，选择对应的 Python 运算函数。
            op_func = self._get_binary_operator(node.op)
            # 执行运算并返回结果。
            return op_func(left, right)

        # 处理一元运算，例如 -a、+a
        if isinstance(node, ast.UnaryOp):
            # 先递归计算操作数。
            operand = self._eval_node(node.operand)
            # 根据一元运算符类型，选择对应函数。
            op_func = self._get_unary_operator(node.op)
            # 执行一元运算并返回结果。
            return op_func(operand)

        # 如果出现白名单之外的 AST 节点，直接拒绝。
        raise ValueError(f"不支持的表达式语法: {type(node).__name__}")

    def _get_binary_operator(self, op: ast.operator):
        """ 将 AST 二元运算符映射为 Python 的实际运算函数 """
        # 建立“AST 运算符类型 -> Python 运算函数”的映射表。
        operator_map = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Mod: operator.mod,
            ast.Pow: operator.pow,
        }

        # 取出当前运算符的类型。
        op_type = type(op)

        # 如果不在白名单中，直接拒绝。
        if op_type not in operator_map:
            raise ValueError(f"不支持的二元运算符: {op_type.__name__}")

        return operator_map[op_type]

    def _get_unary_operator(self, op: ast.unaryop):
        """ 将 AST 一元运算符映射为 Python 的实际运算函数 """
        # 建立“一元运算符类型 -> Python 运算函数”的映射表。
        operator_map = {
            ast.UAdd: operator.pos,
            ast.USub: operator.neg,
        }

        # 取出当前运算符的类型。
        op_type = type(op)

        # 如果不是允许的一元运算，则拒绝。
        if op_type not in operator_map:
            raise ValueError(f"不支持的一元运算符: {op_type.__name__}")

        return operator_map[op_type]