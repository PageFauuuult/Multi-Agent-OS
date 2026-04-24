from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

@dataclass(slots=True)
class RetrievedChunk:
    """
    表示一条标准化后的召回结果，不管来自 BM25 还是向量召回，最后都统一成这个结构
    """
    chunk_id: str
    text: str
    score: float
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """ 把 RetrievedChunk 转成字典 """
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "score": self.score,
        }

@dataclass(slots=True)
class HybridRetrievalResult:
    """
    表示一次双路召回的完整输出
    包括稠密召回结果、稀疏召回结果、融合结果
    """
    query: str
    dense_results: list[RetrievedChunk] = field(default_factory=list)
    sparse_results: list[RetrievedChunk] = field(default_factory=list)
    fused_results: list[RetrievedChunk] = field(default_factory=list)