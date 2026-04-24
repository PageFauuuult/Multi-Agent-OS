from typing import Sequence
from rag.retriever.RetrievedChunk import RetrievedChunk


class RRFusion:
    """
    这个类负责双路召回结果融合，对两路或多路召回结果做统一排序
    融合使用 RRF，因为其简单、高效，并且不依赖不同召回器分数的量纲对齐
    """

    def __init__(self, *, k: int = 60) -> None:
        """ :param k: RRF 融合中的调节参数 """
        self.k = k

    async def fuse(
            self,
            result_sets: Sequence[Sequence[RetrievedChunk]],
            *,
            top_k: int = 10,
    ) -> list[RetrievedChunk]:
        """
        接收多路召回结果，输出融合后的 top-k 结果\n

        :param result_sets: 每一路召回结果列表 [dense_results, sparse_results]
        :param top_k: 最终输出数量
        :return 融合排序后的 RetrievedChunk 列表
        """

        # 计算 RRF 分数
        fused_scores = self._compute_rrf_scores(result_sets)
        # 根据 fused_scores 合并重复 chunk 并排序
        fused_results = self._merge_chunk_payload(result_sets, fused_scores)
        # 取 top_k
        return fused_results[:top_k]

    def _compute_rrf_scores(
            self,
            result_sets: Sequence[Sequence[RetrievedChunk]],
    ) -> dict[str, float]:
        """"
        计算每个 chunk_id 的 RRF 融合分数\n
        score(chunk_id) = sum(1 / (k + rank)) over all result_sets
        """
        fused_scores = {}
        for results in result_sets:
            for rank, chunk in enumerate(results):  # enumerate() 遍历一个可迭代对象，并同时返回索引号和元素本身
                # RRF 核心公式，它只依赖于每一路召回结果的位次 rank 而不是其数值，解决了不同召回算法结果不可比的问题
                fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + 1 / (self.k + rank + 1)
        return fused_scores

    def _merge_chunk_payload(
            self,
            result_sets: Sequence[Sequence[RetrievedChunk]],
            fused_scores: dict[str, float],
    ) -> list[RetrievedChunk]:
        """ 根据融合分数，把重复命中的 chunk 合并，并生成最终排序结果 """

        # chunk_id -> RetrievedChunk
        chunk_map = {}
        for results in result_sets:
            for chunk in results:
                if chunk.chunk_id not in chunk_map:
                    # 取任意一份原始 chunk 保留 text 和 metadata
                    chunk_map[chunk.chunk_id] = chunk

        # 添加融合分数到每个 chunk
        for chunk_id, chunk in chunk_map.items():
            chunk.score = fused_scores[chunk_id]
            chunk.source = "fused"

        # 按 score 降序排序
        fused_list = sorted(chunk_map.values(), key=lambda c: c.score, reverse=True)
        return fused_list