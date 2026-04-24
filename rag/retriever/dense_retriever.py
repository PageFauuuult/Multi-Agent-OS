import asyncio
from infra.vector_store import MilvusVectorStore, VectorSearchResult
from typing import Any, Optional, Sequence

from rag.retriever.RetrievedChunk import RetrievedChunk

class DenseRetriever:
    """
    这个类负责稠密召回，封装了“query 文本 -> query embedding -> Milvus 检索 -> 标准召回结果”的完整流程
    """

    def __init__(
        self,
        vector_store: MilvusVectorStore,
        embedding_client: Any,
        *,
        top_k: int = 10,
        filter_expr: str = "",
        max_concurrency: int = 10
    ) -> None:
        """
        :param vector_store: Milvus 向量存储器
        :param embedding_client: embedding 模型
        :param top_k: 稠密召回数量
        :param filter_expr: 召回的检索过滤规则
        :param max_concurrency: 查询向量库的最大并发数
        """
        self._vector_store = vector_store
        self._embedding_client = embedding_client
        self._default_top_k = top_k
        self._default_filter_expr = filter_expr
        self._max_concurrency = max_concurrency

    async def retrieve(
            self,
            query: str,
            *,
            top_k: Optional[int] = None,
            filter_expr: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """ 执行单条 query 的稠密召回，返回标准化结果列表 """
        vector = await self._embedding_client.embed(query)
        raw_results = await self._vector_store.search(
            vector,
            top_k=top_k if top_k is not None else self._default_top_k,
            filter_expr=filter_expr if filter_expr is not None else self._default_filter_expr,
        )

        return self._convert_results(raw_results)

    async def batch_retrieve(
            self,
            queries: Sequence[str],
            *,
            top_k: Optional[int] = None,
            filter_expr: Optional[str] = None,
    ) -> list[list[RetrievedChunk]]:
        """ 批量执行多条 query 的稠密召回 """
        semaphore = asyncio.Semaphore(self._max_concurrency)  # 控制最大同时执行协程数

        async def retrieve_one(query):
            async with semaphore:  # 先获取许可，如果超过最大并发就等待
                return await self.retrieve(
                    query,
                    top_k=top_k if top_k is not None else self._default_top_k,
                    filter_expr=filter_expr if filter_expr is not None else self._default_filter_expr,
                )

        tasks = [retrieve_one(q) for q in queries]
        # tasks 是一组协程对象，asyncio.gather(*tasks) 会把它们全部拉起，并并发执行，等所有协程完成后返回结果。返回的结果顺序与传入的协程顺序一致。
        return await asyncio.gather(*tasks)

    async def embed_query(self, query: str) -> list[float]:
        """ 把用户 query 转成 embedding """
        vector = await self._embedding_client.embed(query, text_type="query")  # 调用 embedding client
        return vector

    async def embed_document(self, document) -> list[float]:
        """ 把 document 转成 embedding """
        vector = await self._embedding_client.embed(document, text_type="document")
        return vector

    def _convert_results(
            self,
            results: Sequence[VectorSearchResult],
    ) -> list[RetrievedChunk]:
        """ 把 MilvusVectorStore.search() 返回的 VectorSearchResult 转成 RetrievedChunk """
        return [
        RetrievedChunk(
            chunk_id=r.chunk_id,
            text=r.text,
            score=r.score,
            source="dense",
            metadata=r.metadata,
            raw=r.raw
        )
        for r in results
    ]