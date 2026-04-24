import asyncio
import time
import numpy as np
from typing import Optional
import dashscope
from dashscope import TextEmbedding
from redis.asyncio import Redis
from redis.commands.search.field import TextField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

class SemanticCacheClient:
    """
        Redis 语义缓存客户端，负责写入、管理和查询语义缓存
        在用户发送信息时，如果缓存中有语义相近的缓存，则直接返回缓存，节省 Token
    """
    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379, index_name: str = "ema_semantic_cache_idx"):
        """ 初始化 Redis 连接和向量模型配置 """
        dashscope.api_key = "sk-0b12922d859a4f5da649218f93a95997"   # 配置阿里云 API Key
        self.index_name = index_name
        # 连接到本地的 Redis Stack 容器
        # decode_responses=False 是因为我们需要直接存取底层的二进制向量数据
        self.redis_client = Redis(host=redis_host, port=redis_port, decode_responses=False)
        self._thread_pool = None    # 预留给外部传入的线程池

    async def close(self):
        """ 释放资源 """
        await self.redis_client.close()

    async def init_index(self):
        """
            初始化 Redis 向量索引
         """
        try:
            # 检查向量索引是否已经在 redis 中存在
            # ft 代表 Full-Text，这是 Redis Stack 中 RediSearch 模块的专属命名空间。
            # .info() 是一个查询命令，用于获取指定索引（Index）的详细元数据，如果执行成功，说明索引之前已经建好了；如果报错，则创建一个索引
            await self.redis_client.ft(self.index_name).info()
            print("[Cache] Redis 向量索引已存在，跳过创建。")
        except Exception:
            print("[Cache] 正在创建 Redis 向量索引...")

            # 定义数据的骨架 (Schema)
            schema = (
                # 存原始的提问文本
                TextField("query_text"),
                # 存大模型的回答文本
                TextField("response_text"),
                # 当定义 VectorField 时，会告知 Redis这个字段存的不是普通的字符串、数字或者列表，而是一串密集的浮点数数组（向量），需要准备专门的数学计算资源。
                VectorField(
                    "query_vector",
                    "FLAT",  # 指定搜索算法为暴力穷举（把库里所有向量都拿出来比对一次），保证 100% 召回率，适合百万级以下的小数据量。如果数据量上亿就要换成 HNSW
                    {
                        "TYPE": "FLOAT32",
                        "DIM": 1024,  # DIM: 指定向量是 1024 维，因为阿里云 text_embedding_v3 出来的向量是 1024 维。
                        "DISTANCE_METRIC": "COSINE"  # 使用余弦相似度来计算距离。
                    }
                )
            )

            # IndexDefinition 是限制引擎的建立索引的搜索范围（建立搜索树的范围）
            # prefix=["semantic:cache:"]：只搜索键名以 semantic:cache: 开头的数据
            # index_type=IndexType.HASH：只搜索数据结构是 Redis Hash（哈希表）的目标数据
            definition = IndexDefinition(prefix=["semantic:cache:"], index_type=IndexType.HASH)
            await self.redis_client.ft(self.index_name).create_index(fields=schema, definition=definition)
            print("[Cache] Redis 向量索引创建成功！")

    async def search(self, query_text: str, similarity_threshold: float = 0.85) -> Optional[str]:
        """
        查找给定输入文字的近似向量
        先计算给定输入的向量值，再在向量库中计算近邻
        """
        query_vector = await self._get_embedding(query_text)

        # 将 numpy 数组转换为原生的字节流 (Bytes)，这是 Redis 存储和计算向量的底层格式
        vector_bytes = query_vector.tobytes()

        # 距离阈值计算：
        # Redis 使用的是“距离(Distance)”，余弦相似度(Similarity) 越接近 1，表示越相似。
        max_distance = 1.0 - similarity_threshold   # 距离 = 1 - 相似度。所以如果你要求 0.85 的相似度，那允许的最大距离就是 0.15

        # 构建复杂的 RediSearch 查询语句：
        # *=>[KNN 3 @query_vector $vec AS distance] 的意思是：
        # 遍历所有数据(*)，找到与参数 $vec 距离最近的 3 个 (KNN 3) 向量，并把计算出的距离命名为 distance。
        query = (
            Query("*=>[KNN 3 @query_vector $vec AS distance]")
            .sort_by("distance")  # 按距离从小到大排序（最相似的在最前面）
            .return_fields("query_text", "response_text", "distance")  # 告诉 Redis 返回哪些字段给我们
            .dialect(2)  # 使用 RediSearch 的 v2 语法解析器
        )

        # 传入我们要查的向量字节流，执行搜索
        results = await self.redis_client.ft(self.index_name).search(query, {"vec": vector_bytes})
        # 返回格式：
        # Result(
        #     total=3,  # 整数：告诉你一共找到了几条符合条件的数据
        #     docs=[    # 列表：里面装的是具体的 Document 对象（因为我们用了 KNN 3，所以这里最多只有 3 个）
        #         Document(
        #             id='cache:1711800000000',           # 这条数据在 Redis 里的唯一键名
        #             payload=None,
        #             query_text='微服务架构最大的缺点是什么？', # 我们在 return_fields 里要求返回的字段
        #             response_text='这是关于...',             # 缓存的答案
        #             distance='0.12345'                    # 因为我们在查询语句里写了 AS distance，引擎算出的距离就在这里
        #         )
        #     ]
        # )

        # 如果找到了数据
        if results.docs:
            best_match = results.docs[0]
            distance = float(best_match.distance)   # Redis 返回的距离是字符串类型，需要转成浮点数
            if distance <= max_distance:     # 判断距离是否达到预期
                print(f"[缓存命中] 历史提问: '{best_match.query_text}', 距离: {distance:.4f}")
                return best_match.response_text
            else:
                print(f"[未命中] 找到最相似的提问是: '{best_match.query_text}', 但距离 {distance:.4f} 超过了阈值 {max_distance:.4f}")
                return None
        return None

    async def save_to_cache(self, query_text: str, response_text: str):
        """
        将给定输入向量化并缓存进 Redis
        """
        query_vector = await self._get_embedding(query_text)
        cache_id = f"semantic:cache:{int(time.time() * 1000)}"   # 生成一个唯一的时间戳 ID

        # 把数据打包成一个字典，写入 Redis 的 Hash 结构中
        await self.redis_client.hset(
            cache_id,
            mapping={
                "query_text": query_text,
                "response_text": response_text,
                "query_vector": query_vector.tobytes()  # 同样要转成字节流存进去
            }
        )
        print(f"[缓存写入] 成功将新提问 '{query_text}' 写入 Redis。")

    async def _get_embedding(self, text: str) -> np.ndarray:
        """ 调用大模型计算输入文字的向量 """
        loop = asyncio.get_event_loop()
        # TextEmbedding.call 是同步的，扔到线程池里
        resp = await loop.run_in_executor(
            None,  # 使用默认的 ThreadPoolExecutor
            lambda: TextEmbedding.call(
                model=TextEmbedding.Models.text_embedding_v3,
                input=text,
                dimension=1024,
                text_type="query"  # 标记为 Query，提高检索准确度
            )
        )
        if resp.status_code == 200:
            # 提取向量，并将其转换为 numpy 的 float32 数组，因为 Redis 期望接收 32 位浮点数
            return np.array(resp.output["embeddings"][0]["embedding"], dtype=np.float32)
        else:
            raise RuntimeError(f"Embedding 失败: {resp.message}")