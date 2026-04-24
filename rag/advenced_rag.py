import asyncio
from typing import Any, Optional, List
from pymilvus import MilvusClient
from core.config import app_config
from infra.embedding_client import AsyncEmbeddingClient
from infra.llm_client import AsyncLLMClient
from infra.vector_store import MilvusVectorStore
from rag.query_transform import QueryTransform, QueryTransformResult
from rag.reranker import Reranker, RerankResult
from rag.retriever.RetrievedChunk import RetrievedChunk
from rag.retriever.dense_retriever import DenseRetriever
from rag.retriever.fusion import RRFusion
from rag.retriever.hybrid_retriever import HybridRetriever
from rag.retriever.sparse_retriever import SparseRetriever

class AdvancedRAG:
    """
    RAG 检索系统
    """
    def __init__(self,
                 *,
                 enable_query_transform: bool = True,
                 embedding_client: AsyncEmbeddingClient = None,
                 llm_client: AsyncLLMClient = None,
                 vector_store: MilvusVectorStore = None,
                 dense_retriever: DenseRetriever = None,
                 sparse_retriever: SparseRetriever = None,
                 fusion: RRFusion = None,
                 hybrid_retriever: HybridRetriever = None,
                 reranker: Reranker = None,
                 ):
        """
        :param enable_query_transform: 是否启用查询转换
        :param embedding_client: Embedding 客户端
        :param llm_client: LLM 客户端，用于查询转换
        :param vector_store: 向量存储客户端
        :param dense_retriever: 稠密召回器
        :param sparse_retriever: 稀疏召回器
        :param fusion: 双路召回融合器
        :param hybrid_retriever: 双路召回总编排器，如果传入了此项，那么传入的稠密召回器、稀疏召回器和融合器会被忽略
        :param reranker: 召回结果重排器
        """
        # Embedding 客户端
        self._embedding_client = embedding_client or AsyncEmbeddingClient(
            model_name="text-embedding-v3",
            dimension=1024,
            default_batch_size=5,
            max_concurrency=2
        )

        # LLM 客户端
        if llm_client:
            self._llm_client = llm_client
        else:
            self._llm_client = AsyncLLMClient.create_aliyun()

        # 向量存储客户端
        self._vector_store = vector_store or MilvusVectorStore(
            default_output_fields=["id", "text", "source_file", "parser", "H1", "H2", "H3", "has_table"]
        )

        if hybrid_retriever is None:
            # 稠密召回器
            self._dense_retriever = dense_retriever or DenseRetriever(
                self._vector_store,
                self._embedding_client,
                top_k=5,
                max_concurrency=2
            )
            # 稀疏召回器
            if sparse_retriever is None:
                self._corpus = self._load_corpus_from_milvus(limit=100)
                self._sparse_retriever = sparse_retriever or SparseRetriever(corpus=self._corpus, default_top_k=5)
            else:
                self._sparse_retriever = sparse_retriever
            # 双路召回融合器
            self._fusion = fusion or RRFusion()
            # 双路召回总编排器
            self._hybrid_retriever = HybridRetriever(
                self._dense_retriever,
                self._sparse_retriever,
                self._fusion
            )
        else:
            self._hybrid_retriever = hybrid_retriever

        # 查询转换器
        self._enable_query_transform = enable_query_transform
        self._query_transform = QueryTransform(self._llm_client) if self._enable_query_transform else None

        # 重排器
        self._reranker = reranker or Reranker(
            model_name="resources/bge-reranker-base",
            use_fp16=False,
            normalize=False,
            default_top_k=5,
            max_candidates=30,
            max_concurrency=4,
        )

    async def init(self):
        await self._vector_store.connect()
        await self._sparse_retriever.build_index()

    async def run(
            self,
            query: str,
            *,
            enable_query_transform: bool = None,
            top_k: int = 5,
    ) -> RerankResult:
        """
        执行单条 query 的完整第二阶段流程
        1. Query Transformation
        2. HybridRetriever 双路召回
        3. 融合 + Reranker 重排
        """
        # 查询转换
        enable_query_transform = enable_query_transform if enable_query_transform else self._enable_query_transform
        if enable_query_transform:
            transform = QueryTransform(self._llm_client)
            transform_result: QueryTransformResult = await transform.transform(query)
            queries_to_retrieve = transform_result.retrieval_queries
        else:
            queries_to_retrieve = [query]
        print("查询转换结果：")
        for query in queries_to_retrieve:
            print(query)

        # 批量调用 hybrid retriever 获取 fused_results
        hybrid_results = await self._hybrid_retriever.batch_retrieve(
            queries=queries_to_retrieve,
            top_k=top_k,
        )

        # 收集所有子查询的 fused_results
        all_candidates: List[RetrievedChunk] = []
        print("召回结果：")
        for hr in hybrid_results:
            for r in hr.fused_results:
                print(r)
            all_candidates.extend(hr.fused_results)

        # 调用 reranker 排序
        rerank_result: RerankResult = await self._reranker.rerank(
            query=query,
            candidates=all_candidates,
            top_k=top_k
        )
        print("重排结果：")
        for query in rerank_result.reranked_results:
            print(query)

        return rerank_result

    async def batch_run(
            self,
            queries: List[str],
            *,
            top_k: int = 5,
            enable_query_transform: bool = True,
            max_concurrency: int = 2
    ) -> List[RerankResult]:
        """
        批量执行第二阶段完整流程
        """
        semaphore = asyncio.Semaphore(max_concurrency)

        async def process_one(q: str) -> RerankResult:
            async with semaphore:
                return await self.run(
                    q,
                    top_k=top_k,
                    enable_query_transform=enable_query_transform
                )

        tasks = [process_one(q) for q in queries]
        return await asyncio.gather(*tasks)

    def _load_corpus_from_milvus(
            self,
            limit: int = 10000,
    ) -> list[dict[str, Any]]:
        """
        从第一阶段的 Milvus Lite 中读取所有 chunk，
        转成 SparseRetriever 需要的 corpus 格式。
        """
        client = MilvusClient(uri=app_config.get("milvus", "db_path"))

        # 这里把你可能用到的字段都取出来。
        # 如果你的 metadata 字段名后续增多，可以继续往里加。
        records = client.query(
            collection_name=app_config.get("milvus", "collection_name"),
            filter="",  # 不加过滤条件，读取整表
            limit=limit,
        )

        corpus = []
        i = 0
        for r in records:
            i += 1
            metadata = {
                k: v for k, v in r.items()
                if k not in {"id", "text"}
            }

            corpus.append({
                "chunk_id": r["id"],  # 注意：Milvus 里叫 id，SparseRetriever 里要叫 chunk_id
                "text": r["text"],
                "metadata": metadata,
            })

        client.close()
        return corpus