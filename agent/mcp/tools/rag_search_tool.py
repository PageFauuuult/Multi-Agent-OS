from __future__ import annotations

from typing import Any

from mcp.schemas import ToolParameterSpec, ToolResult, ToolSpec
from mcp.tools.base import BaseTool
from rag.advenced_rag import AdvancedRAG
from rag.reranker import RerankResult
from rag.retriever.RetrievedChunk import RetrievedChunk


class RAGSearchTool(BaseTool):
    """
    基于第二阶段 AdvancedRAG 封装的检索工具

    功能：\n
    1. 接收一个 query\n
    2. 调用 AdvancedRAG 执行“查询改写 -> 混合召回 -> 重排”\n
    3. 将结果整理成统一的 ToolResult 返回给 Executor / Registry
    """

    def __init__(
        self,
        rag: AdvancedRAG | None = None,
        *,
        default_top_k: int = 5,
        default_enable_query_transform: bool = True,
        include_full_text: bool = True,
        auto_init: bool = True,
    ) -> None:
        """
        初始化 RAGSearchTool。

        :param rag: 可选，外部传入已经构造好的 AdvancedRAG 实例。如果不传，则工具内部自己创建一个默认的 AdvancedRAG。
        :param default_top_k: 默认返回多少条重排结果
        :param default_enable_query_transform: 默认是否启用查询改写
        :param include_full_text: 返回结果中是否带完整 chunk 文本
        :param auto_init: 是否在第一次运行时自动调用 rag.init()
        """
        self._rag = rag or AdvancedRAG(
            enable_query_transform=default_enable_query_transform
        )
        self._default_top_k = default_top_k
        self._default_enable_query_transform = default_enable_query_transform
        self._include_full_text = include_full_text
        self._auto_init = auto_init

        self._initialized = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="rag_search",
            description="调用 AdvancedRAG 执行知识检索、融合与重排。",
            parameters=[
                ToolParameterSpec(
                    name="query",
                    type="string",
                    description="要检索的问题或查询语句。",
                    required=True,
                ),
                ToolParameterSpec(
                    name="top_k",
                    type="integer",
                    description="返回的重排结果条数。",
                    required=False,
                    default=self._default_top_k,
                ),
                ToolParameterSpec(
                    name="enable_query_transform",
                    type="boolean",
                    description="是否启用查询改写。",
                    required=False,
                    default=self._default_enable_query_transform,
                ),
            ],
        )

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        """ 执行一次 RAG 检索工具调用 """
        try:
            self.validate_arguments(arguments)

            # 取出 query 参数
            query = arguments.get("query", "")
            if not isinstance(query, str):
                raise TypeError("参数 query 必须是字符串。")
            query = query.strip()
            if not query:
                raise ValueError("参数 query 不能为空。")

            top_k = arguments.get("top_k", self._default_top_k)
            if not isinstance(top_k, int):
                raise TypeError("参数 top_k 必须是整数。")
            if top_k <= 0:
                raise ValueError("参数 top_k 必须大于 0。")

            enable_query_transform = arguments.get(
                "enable_query_transform",
                self._default_enable_query_transform,
            )
            if not isinstance(enable_query_transform, bool):
                raise TypeError("参数 enable_query_transform 必须是布尔值。")

            # 如果开启了自动初始化，并且底层 RAG 还没初始化，则先初始化一次
            if self._auto_init and not self._initialized:
                await self._rag.init()
                self._initialized = True

            # 调用 AdvancedRAG 主流程
            rag_result = await self._rag.run(
                query=query,
                top_k=top_k,
                enable_query_transform=enable_query_transform,
            )

            # 将 RerankResult 转成适合工具统一返回的结构化字典
            output = self._build_output(
                query=query,
                top_k=top_k,
                enable_query_transform=enable_query_transform,
                rag_result=rag_result,
            )

            # 返回成功结果。
            return ToolResult(
                tool_name=self.spec.name,
                success=True,
                output=output,
                error_message=None,
            )

        except Exception as e:
            # 无论底层哪里报错，最终都包装成统一失败结果。
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output={},
                error_message=str(e),
            )

    def _build_output(
        self,
        *,
        query: str,
        top_k: int,
        enable_query_transform: bool,
        rag_result: RerankResult,
    ) -> dict[str, Any]:
        """ 将 AdvancedRAG 的原始返回结果整理成统一输出格式 """
        # 将重排结果列表转换成“可 JSON 化”的普通字典列表。
        items = [
            self._serialize_chunk(chunk)
            for chunk in rag_result.reranked_results
        ]

        # 返回结构化结果，方便 Executor / Finalizer / 前端后续使用。
        return {
            "query": query,
            "result_count": len(items),
            "results": items,
        }

    def _serialize_chunk(self, chunk: RetrievedChunk) -> dict[str, Any]:
        """ 将单个 RetrievedChunk 序列化为普通字典 """
        # 先构造基础字段，这些字段通常最有价值。
        data = {
            "chunk_id": chunk.chunk_id,
            "score": chunk.score,
            "source": chunk.source,
            "metadata": chunk.metadata,
        }

        # 根据配置决定是否返回全文文本。
        if self._include_full_text:
            data["text"] = chunk.text

        return data