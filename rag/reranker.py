import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence
from dataclasses import dataclass, field
from rag.retriever.RetrievedChunk import RetrievedChunk
from FlagEmbedding import FlagReranker


@dataclass(slots=True)
class RerankResult:
    """ 表示一次完整的重排结果 """
    query: str
    candidates: list[RetrievedChunk] = field(default_factory=list)
    reranked_results: list[RetrievedChunk] = field(default_factory=list)

class Reranker:
    """
    Reranker 重排类，负责对候选 chunks 做二次排序
    """
    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-reranker-base",
        use_fp16: bool = False,
        normalize: bool = False,
        default_top_k: int = 5,
        max_candidates: int = 30,
        max_concurrency: int = 4,
        thread_pool_workers: int = 2,
    ) -> None:
        """
        :param model_name: BGE-Reranker 模型名
        :param use_fp16: 是否启用 fp16 加速推理
        :param normalize: 是否将分数归一化
        :param default_top_k: 默认返回的重排结果数量
        :param max_candidates: 单次送入重排模型的最大候选数量
        :param max_concurrency: 批量重排时最大并发数
        :param thread_pool_workers: 用于包装同步推理的线程池大小
        """
        self._model_name = model_name
        self._use_fp16 = use_fp16
        self._normalize = normalize
        self._default_top_k = default_top_k
        self._max_candidates = max_candidates
        self._max_concurrency = max_concurrency
        self._thread_pool = ThreadPoolExecutor(max_workers=thread_pool_workers)

        self._model = FlagReranker(self._model_name, use_fp16=self._use_fp16)

    async def close(self) -> None:
        """ 释放线程池资源 """
        self._thread_pool.shutdown()

    async def rerank(
            self,
            query: str,
            candidates: list[RetrievedChunk],
            *,
            top_k: int = 5
    ) -> RerankResult:
        """
        执行一次召回结果重排\n

        :param query: 用户查询
        :param candidates: 候选块列表，通常来自 fused_results
        :param top_k: 最终返回的数量
        :return: RerankResult
        """
        _top_k = top_k if top_k > 0 else self._default_top_k
        if not candidates:
            return RerankResult(query=query, candidates=[], reranked_results=[])

        # 先限制送入 reranker 的候选规模
        limited_candidates = list(candidates[:self._max_candidates])

        # 构造 query-doc 对
        sentence_pairs = [(query, chunk.text) for chunk in limited_candidates]

        # 调用模型打分
        scores = await self._score_pairs(sentence_pairs)
        if len(scores) != len(limited_candidates):
            raise RuntimeError(
                f"Reranker 返回分数数量与候选数量不一致："
                f"{len(scores)} != {len(limited_candidates)}"
            )

        # 拷贝出新结果，避免直接修改上游传入对象
        reranked_chunks = self._convert_results(limited_candidates, scores)

        # 按 rerank score 降序排序
        reranked_chunks.sort(key=lambda c: c.score, reverse=True)

        # 截断 top_k
        reranked_chunks = reranked_chunks[:top_k]

        return RerankResult(
            query=query,
            candidates=limited_candidates,
            reranked_results=reranked_chunks
        )

    async def batch_rerank(
            self,
            queries: list[str],
            candidates_list: list[list[RetrievedChunk]],
            *,
            top_k: int = 5
    ) -> list[RerankResult]:
        """
        批量执行重排

        :param queries: query 列表
        :param candidates_list: 每个 query 对应的候选块列表
        :param top_k: 所有请求共享的 top_k
        :return: list[RerankResult]
        """
        if len(queries) != len(candidates_list):
            raise ValueError(
                f"queries 与 candidates_list 长度不一致："
                f"{len(queries)} != {len(candidates_list)}"
            )

        semaphore = asyncio.Semaphore(self._max_concurrency)

        async def rerank_one(query: str, candidates: list[RetrievedChunk]) -> RerankResult:
            async with semaphore:
                return await self.rerank(query, candidates, top_k=top_k)

        tasks = [
            rerank_one(query, candidates)
            for query, candidates in zip(queries, candidates_list)
        ]
        return await asyncio.gather(*tasks)

    async def _score_pairs(
            self,
            sentence_pairs: Sequence[tuple[str, str]]
    ) -> list[float]:
        """
        对 query-doc 对进行打分
        """
        if not sentence_pairs:
            return []

        loop = asyncio.get_event_loop()

        def run_model() -> list[float]:
            scores = self._model.compute_score(
                list(sentence_pairs),
                normalize=self._normalize,
            )

            # compute_score 可能返回单个 float，也可能返回 list[float]
            if isinstance(scores, (int, float)):
                return [float(scores)]
            return [float(score) for score in scores]

        return await loop.run_in_executor(self._thread_pool, run_model)

    def _convert_results(
            self,
            limited_candidates: list[RetrievedChunk],
            scores: list[float]
    ) -> list[RetrievedChunk]:
        """ 将重排结果重写为 RetrievedChunk，避免直接修改上游传入对象 """
        reranked_chunks = []
        for chunk, score in zip(limited_candidates, scores):
            reranked_chunks.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=float(score),
                    source="reranked",
                    metadata={
                        **chunk.metadata,
                        "retrieval_score": chunk.score,
                        "retrieval_source": chunk.source,
                    },
                    raw=chunk.raw,
                )
            )

        return reranked_chunks

