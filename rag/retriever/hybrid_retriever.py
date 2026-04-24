import asyncio
from rag.retriever.RetrievedChunk import HybridRetrievalResult
from rag.retriever.dense_retriever import DenseRetriever
from rag.retriever.fusion import RRFusion
from rag.retriever.sparse_retriever import SparseRetriever
from typing import Optional, Sequence

class HybridRetriever:
    """
    这是整个双路召回的总编排器。\n
    它负责并发调度稠密召回和稀疏召回，再调用融合模块输出最终结果。\n
    这个类实际上就是第二阶段“混合检索入口”
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        sparse_retriever: SparseRetriever,
        fusion_strategy: RRFusion,
        *,
        output_top_k: int = 10,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
        max_concurrency: Optional[int] = 3,
    ) -> None:
        """
        :param dense_retriever: DenseRetriever 实例
        :param sparse_retriever: SparseRetriever 实例
        :param fusion_strategy: RRFusion 实例
        :param output_top_k: 最终输出 top-k
        :param dense_top_k: 稠密召回 top-k
        :param sparse_top_k: 稀疏召回 top-k
        :param max_concurrency: 并发限制
       """
        self._dense_retriever = dense_retriever
        self._sparse_retriever = sparse_retriever
        self._fusion_strategy = fusion_strategy
        self._default_top_k = output_top_k
        self._dense_top_k = dense_top_k
        self._sparse_top_k = sparse_top_k
        self._max_concurrency = max_concurrency

    async def retrieve(
            self,
            query: str,
            *,
            top_k: Optional[int] = None,
            dense_top_k: Optional[int] = None,
            sparse_top_k: Optional[int] = None,
            dense_filter_expr: str = None,
    ) -> HybridRetrievalResult:
        """ 执行一次完整双路召回，返回 dense/sparse/fused 结果 """
        top_k = top_k or self._default_top_k
        dense_top_k = dense_top_k or self._dense_top_k
        sparse_top_k = sparse_top_k or self._sparse_top_k

        # 并发执行双路召回
        dense_task = self._dense_retriever.retrieve(query, top_k=dense_top_k, filter_expr=dense_filter_expr)
        sparse_top_k = self._sparse_retriever.retrieve(query, top_k=sparse_top_k)
        dense_results, sparse_results = await asyncio.gather(dense_task, sparse_top_k)

        # 融合
        fused_results = await self._fusion_strategy.fuse([dense_results, sparse_results], top_k=top_k)

        results = HybridRetrievalResult(
            query=query,
            dense_results=dense_results,
            sparse_results=sparse_results,
            fused_results=fused_results,
        )

        return results

    async def batch_retrieve(
            self,
            queries: Sequence[str],
            *,
            top_k: Optional[int] = None,
            dense_top_k: Optional[int] = None,
            sparse_top_k: Optional[int] = None,
            dense_filter_expr: str = "",
    ) -> list[HybridRetrievalResult]:
        """ 批量双路召回 """
        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def retrieve_one(q):
            async with semaphore:
                return await self.retrieve(q, top_k=top_k, dense_top_k=dense_top_k, sparse_top_k=sparse_top_k, dense_filter_expr=dense_filter_expr)

        tasks = [retrieve_one(q) for q in queries]
        return await asyncio.gather(*tasks)