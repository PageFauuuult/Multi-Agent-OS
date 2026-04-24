from __future__ import annotations
from core.config import app_config
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

try:
    from pymilvus import MilvusClient
except ImportError:  # pragma: no cover - 当前环境未安装时，给出更友好的报错
    MilvusClient = None  # type: ignore[assignment]


@dataclass(slots=True)
class VectorSearchResult:
    """
    标准化后的单条向量检索结果。

    说明：
    `chunk_id`：分块唯一标识，通常对应第一阶段 ETL 写入时的 `chunk_id` / `id`
    `text`：分块正文
    `score`：上层统一使用的排序分值。这里直接透传 Milvus 返回值
      不在基础设施层做“相似度/距离”二次换算，避免过早引入业务假设
    `metadata`：除主字段外的所有附加信息，供上层做调试、过滤或展示
    `raw`：保留 Milvus 原始命中结果，便于排障或后续扩展
    """

    chunk_id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """
        转成字典，方便 FastAPI 序列化或与其它检索模块统一格式。
        """
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "score": self.score,
            "metadata": self.metadata,
            "raw": self.raw,
        }


class MilvusVectorStore:
    """
    Milvus 向量存储访问层\n
    - collection_name(): 暴露集合名，方便上层调试或日志输出
    - connect(): 异步初始化 Milvus 客户端，并校验目标集合是否存在
    - close(): 释放底层客户端与线程池资源
    - has_collection(): 检查目标集合是否存在
    - describe_collection(): 获取集合描述信息
    - search(): 执行单条查询向量的 Top-K 检索
    - batch_search(): 执行批量向量检索
    - get_by_ids(): 按主键批量获取原始记录
    """

    def __init__(
        self,
        *,
        vector_field: str = "vector",
        id_field: str = "chunk_id",
        text_field: str = "text",
        default_search_params: Optional[dict[str, Any]] = None,
        default_output_fields: Optional[list[str]] = None,
        thread_pool_workers: int = 4,
    ) -> None:
        """
        初始化向量存储客户端\n
        :param vector_field: 向量字段名。第一阶段 ETL 当前默认写入为 `vector`
        :param id_field: 主键字段名。默认为 `id`
        :param text_field: 正文文本字段名。默认为 `text`
        :param default_search_params: 默认检索参数，可由上层按需覆盖
        :param default_output_fields: 默认返回的查询字段。若为 `None`，则沿用 Milvus SDK 默认行为
        :param thread_pool_workers: 用于包装同步 SDK 的线程池大小
        """

        if MilvusClient is None:
            raise ImportError(
                "未检测到 `pymilvus` 依赖，无法使用 MilvusVectorStore。"
                "请先安装 pymilvus 后再运行检索模块。"
            )

        self._db_path = app_config.get("milvus", "db_path")   # Milvus Lite 本地数据库路径
        self._collection_name = app_config.get("milvus", "collection_name")     # 目标集合名
        self._vector_field = vector_field
        self._id_field = id_field
        self._text_field = text_field
        self._default_search_params = default_search_params or {
            "metric_type": "COSINE",
            "params": {},
        }
        self._default_output_fields = default_output_fields

        # 注意：MilvusClient 是同步客户端，在 FastAPI / asyncio 环境中直接调用会阻塞事件循环，因此这里专门准备一个线程池。
        self._thread_pool = ThreadPoolExecutor(max_workers=thread_pool_workers)
        self._client: Optional[MilvusClient] = None

    @property
    def collection_name(self) -> str:
        """ 暴露集合名，方便上层调试或日志输出 """
        return self._collection_name

    async def connect(self) -> None:
        """
        异步初始化 Milvus 客户端，并校验目标集合是否存在\n
        不写在 __init__ 里是为了贴合异步生命周期管理习惯，便于在 FastAPI lifespan 中显式启动与关闭
        """
        if self._client is not None:
            return

        # 创建客户端本身非常轻，但集合校验属于 I/O 操作，因此仍统一走线程池包装。
        self._client = MilvusClient(uri=self._db_path)
        exists = await self._run_sync(self._client.has_collection, self._collection_name)
        if not exists:
            raise ValueError(
                f"Milvus collection '{self._collection_name}' 不存在。"
                "请先完成第一阶段 ETL 入库，或确认集合名配置是否正确。"
            )

    async def close(self) -> None:
        """
        释放底层客户端与线程池资源
        """
        if self._client is not None:
            await self._run_sync(self._client.close)
            self._client = None

        self._thread_pool.shutdown(wait=True)

    async def has_collection(self) -> bool:
        """
        检查目标集合是否存在。
        """
        client = self._get_client()
        return await self._run_sync(client.has_collection, self._collection_name)

    async def describe_collection(self) -> dict[str, Any]:
        """
        获取集合描述信息。这个方法主要用于：启动时自检；调试集合 schema；排查“字段名不一致”之类的问题。
        """
        client = self._get_client()
        return await self._run_sync(client.describe_collection, self._collection_name)

    async def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 10,
        filter_expr: str = "",
        output_fields: Optional[list[str]] = None,
        search_params: Optional[dict[str, Any]] = None,
    ) -> list[VectorSearchResult]:
        """
        执行单条查询向量的 Top-K 检索。\n
        :param query_vector: 查询向量
        :param top_k: 返回命中数量
        :param filter_expr: Milvus 过滤表达式，可用于按文档、标签、来源过滤
        :param output_fields: 希望 Milvus 返回的字段列表
        :param search_params: 覆盖默认检索参数，例如 metric、索引参数等
        :return: 标准化后的 `VectorSearchResult` 列表，便于上层继续融合 / 重排
        """
        # 也调用 batch_search()，只是批量只有 1
        batch_results = await self.batch_search(
            query_vectors=[query_vector],
            top_k=top_k,
            filter_expr=filter_expr,
            output_fields=output_fields,
            search_params=search_params,
        )
        return batch_results[0] if batch_results else []

    async def batch_search(
        self,
        query_vectors: Sequence[Sequence[float]],
        *,
        top_k: int = 10,
        filter_expr: str = "",
        output_fields: Optional[list[str]] = None,
        search_params: Optional[dict[str, Any]] = None,
    ) -> list[list[VectorSearchResult]]:
        """
        执行批量向量检索。\n

        这里统一返回二维数组：\n
        - 第一维：每个 query
        - 第二维：该 query 对应的命中列表
        """
        if not query_vectors:
            return []

        client = self._get_client()
        fields = output_fields if output_fields is not None else self._default_output_fields
        params = search_params or self._default_search_params

        raw_results = await self._run_sync(
            client.search,      # 返回的结果是：[[hit1, hit2, hit3], [hit1, hit2, hit3], ...]
            collection_name=self._collection_name,
            data=list(query_vectors),
            filter=filter_expr,
            limit=top_k,
            output_fields=fields,
            search_params=params,
        )

        normalized_batches: list[list[VectorSearchResult]] = []
        for result in raw_results:
            normalized_batches.append([self._normalize_hit(hit) for hit in result])
        return normalized_batches

    async def get_by_ids(
        self,
        ids: Iterable[str],
        *,
        output_fields: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """
        按主键批量获取原始记录
        """
        id_list = [item for item in ids if item]
        if not id_list:
            return []

        client = self._get_client()
        fields = output_fields if output_fields is not None else self._default_output_fields
        filter_expr = self._build_in_filter(self._id_field, id_list)        # 构造一个针对 id 的过滤表达式

        return await self._run_sync(
            client.query,
            collection_name=self._collection_name,
            filter=filter_expr,
            output_fields=fields,
            limit=len(id_list),
        )

    def _normalize_hit(self, hit: dict[str, Any]) -> VectorSearchResult:
        """
        将 Milvus 原始命中结构整理为上层统一格式
        """
        # hit 的格式
        # {
        #     "id": "xxx",                # 主键（有时在 entity 里）
        #     "distance": 0.123,          # 或 score
        #     "score": 0.123,             # 有些版本用这个
        #     "entity": {
        #         "id": "...",
        #         "text": "...",
        #          ...
        #     }
        # }
        entity = dict(hit.get("entity") or {})

        # 尽量从 entity 中取主键；如果底层返回结构不同，再回退到 hit 本身。
        chunk_id_value = entity.pop(self._id_field, None) or hit.get("id") or ""

        text_value = entity.pop(self._text_field, "")

        # 不把向量本身返回给上层，避免：调试输出过大；不必要的网络/序列化开销；API 响应中泄露无意义的大字段
        entity.pop(self._vector_field, None)

        # Milvus 常见返回字段是 `distance`，部分封装里也可能是 `score`。
        # 这里做兼容处理，但不主动改写其数值语义。
        score_value = hit.get("score")
        if score_value is None:
            score_value = hit.get("distance", 0.0)

        return VectorSearchResult(
            chunk_id=str(chunk_id_value),
            text=str(text_value),
            score=float(score_value),
            metadata=entity,
            raw=dict(hit),
        )

    def _build_in_filter(self, field_name: str, values: Sequence[str]) -> str:
        """
        构造 `field in [...]` 形式的 Milvus 过滤表达式\n
        因为本项目的主键是字符串，所以这里需要安全地做一次转义，避免引号导致表达式拼接错误
        """
        escaped_values = [f'"{self._escape_string(value)}"' for value in values]
        return f"{field_name} in [{', '.join(escaped_values)}]"
        # 返回示例：id in ["chunk_123", "chunk_456"]

    @staticmethod
    def _escape_string(value: str) -> str:
        """
        对过滤表达式中的字符串做最小必要转义
        """
        return value.replace("\\", "\\\\").replace('"', '\\"')

    def _get_client(self) -> MilvusClient:
        """
        获取已连接的客户端\n
        如果上层忘记先调用 `connect()`，这里给出明确错误，比让后续某个空指针异常在深处炸掉更容易排查
        """
        if self._client is None:
            raise RuntimeError(
                "MilvusVectorStore 尚未连接。请先调用 `await connect()` 完成初始化。"
            )
        return self._client

    async def _run_sync(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        """
        把同步 SDK 调用包装到线程池中执行
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._thread_pool,
            lambda: func(*args, **kwargs),
        )
