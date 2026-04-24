from typing import Any, Callable, Optional, Sequence
from rag.retriever.RetrievedChunk import RetrievedChunk
import numpy as np
from rank_bm25 import BM25Okapi

class SparseRetriever:
    """
    这个类负责 BM25 稀疏召回：管理 BM25 索引、执行稀疏召回、返回标准结果
    """
    def __init__(
        self,
        corpus: Sequence[dict[str, Any]],
        *,
        default_top_k: int = 10,
        tokenizer: Optional[Callable[[str], list[str]]] = None,
    ) -> None:
        """
        :param corpus: 被检索的文档集合，[{'chunk_id': str, 'text': str, 'metadata': dict}, ...]
        :param default_top_k: 最大召回数量
        :param tokenizer: 分词函数
        """
        self._corpus = corpus
        self._default_top_k = default_top_k
        self._tokenizer = tokenizer
        self._index = None     # BM25 的实例对象

    async def build_index(self) -> None:
        """ 根据传入语料构建 BM25 索引，一般在初始化后或者启动时调用一次 """
        tokenized_texts = [self._preprocess_text(c['text']) for c in self._corpus]
        # BM25 检索算法实现，输入一组tokenized 文本，然后可以用 query 的 token 来计算每条文本的相似度分数
        self._index = BM25Okapi(tokenized_texts)    # 不同文档中相同的 token 会有不同的分数
        return None

    async def retrieve(
            self,
            query: str,
            *,
            top_k: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        """ 执行单条 query 的 BM25 检索，返回 top-k 命中结果 """
        if self._index is None:
            raise RuntimeError("BM25 索引未构建，请先调用 build_index()")

        tokens = self._preprocess_text(query)
        scores = self._index.get_scores(tokens)     # 如果一个 token 在一篇文档中出现，会根据权重值为该文档加上一个分数。所有 token 会为每篇文档产生一个总分。
        top_k = top_k or self._default_top_k
        # 对分数进行排序，argsort按升序排，所以用[::-1]转成降序，并取top_k个最高分数索引
        top_indices = np.argsort(scores)[::-1][:top_k]
        top_scores = [scores[i] for i in top_indices]

        return self._convert_hits(top_indices, top_scores)

    async def batch_retrieve(
            self,
            queries: Sequence[str],
            *,
            top_k: Optional[int] = None,
    ) -> list[list[RetrievedChunk]]:
        """ 批量执行多条 query 的 BM25 检索 """
        results = []
        for query in queries:
            results.append(await self.retrieve(query, top_k=top_k))
        return results

    def _preprocess_text(self, text: str) -> list[str]:
        """ 对文本做预处理和分词，生成 BM25 所需 token 序列 """
        if self._tokenizer:
            return self._tokenizer(text)
            # 默认中文分词
        import jieba
        return list(jieba.cut(text))

    def _convert_hits(
            self,
            hit_indices: Sequence[int],
            hit_scores: Sequence[float],
    ) -> list[RetrievedChunk]:
        """ 把 BM25 命中的文档下标和分数转成统一的 RetrievedChunk """
        results = []
        for idx, score in zip(hit_indices, hit_scores):
            c = self._corpus[idx]
            results.append(RetrievedChunk(
                chunk_id=c['chunk_id'],
                text=c['text'],
                score=score,
                source="sparse",
                metadata=c['metadata'],
                raw={}
            ))
        return results