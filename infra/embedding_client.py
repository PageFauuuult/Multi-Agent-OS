import asyncio
import dashscope
from core.config import app_config
from dashscope import TextEmbedding
from typing import Literal, List

class AsyncEmbeddingClient:
    """ 异步 Embedding 客户端 """
    def __init__(
            self,
            *,
            model_name: str,
            dimension: int = 1024,
            default_batch_size: int = 10,
            max_concurrency: int = 5
    ) -> None:
        dashscope.api_key = app_config.get("aliyun", "api-key")
        self.model_name = model_name
        self.dimension = dimension
        self.default_batch_size = default_batch_size
        self.max_concurrency = max_concurrency

    async def embed(
            self,
            text: str,
            *,
            text_type: Literal["query", "document"] = "query",
    ) -> list[float]:
        """ 单条文本向量化 """
        results = await self.embed_batch([text], text_type=text_type, batch_size=self.default_batch_size)
        return results[0]

    async def embed_batch(
            self,
            texts: list[str],
            *,
            text_type: Literal["query", "document"] = "query",
            batch_size: int | None = None,
    ) -> list[list[float]]:
        """ 批量文本向量化 """
        if not texts:
            return []

        _batch_size = batch_size or self.default_batch_size
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def fetch_batch(batch_texts: List[str]) -> list[list[float]]:
            async with semaphore:
                # 使用 asyncio 的默认线程池将同步的 DashScope API 变成异步非阻塞
                loop = asyncio.get_running_loop()
                resp = await loop.run_in_executor(
                    None,
                    lambda: TextEmbedding.call(
                        model=self.model_name,
                        input=batch_texts,
                        dimension=self.dimension,
                        text_type=text_type,
                    )
                )

                if resp.status_code != 200:
                    raise RuntimeError(
                        f"Embedding 调用失败 | code={resp.status_code} | msg={resp.message}"
                    )
                # 在分布式系统中处理批处理任务时，绝不能假定返回的数据顺序和传入时一致。
                # 阿里云的 API 响应体会带有一个 text_index 字段，我们需要根据该字段进行一次防卫性排序，确保 embeddings[0] 绝对对应 texts[0]
                embeddings = sorted(
                    resp.output["embeddings"],
                    key=lambda item: item["text_index"]
                )
                return [item["embedding"] for item in embeddings]

        # 1. 将 Chunk 分成多个安全大小的 Batch
        tasks = []
        for i in range(0, len(texts), _batch_size):
            batch = texts[i: i + batch_size]
            # 将协程任务加入列表，此时并未开始执行
            tasks.append(fetch_batch(batch))

        # 2. asyncio.gather 并发拉起所有任务，由于有 semaphore 的保护，这几百个任务会自动排队，保持最高不超过 max_concurrency 的并发度去请求阿里云
        batch_results = await asyncio.gather(*tasks)    # *是Python的解包运算符，将列表的元素平铺到参数列表里传递

        # 3. 展平二维数组 (List[List[List[float]]] -> List[List[float]])
        # 初始输入：texts 是一维列表，假设有 100 个 Chunk。[text1, text2, ..., text100]，我们按 batch_size=25 切分，生成了 4 个批次。
        # 并发请求：4 个 fetch_batch 任务并发执行。每个任务返回一个二维数组（List[List[float]]，即 25 个 Chunk 对应的 25 个浮点数数组）。
        # gather 会把这 4 个任务的返回值装进一个大列表里返回。所以 batch_results 实际上是一个三维数组 (List[List[List[float]]])：[ [25个向量], [25个向量], [25个向量], [25个向量] ]
        # 但下游期待的是一个包含 100 个向量的二维数组。所以这里要将三维数组展开成二维数组
        final_embeddings: list[list[float]] = []
        for one in batch_results:
            final_embeddings.extend(one)

        print(f"[Embedding] 成功获取 {len(final_embeddings)} 个向量。")
        return final_embeddings

# 在早期的 NLP 模型中，生成向量的过程是对称的。你喂给它一段话，它就吐出一个向量，不区分这段话是用作什么目的。但在真实的 RAG 业务场景中，我们面临的绝大多数是非对称检索：
# Query (查询)：通常极短，比如“微服务架构的缺点”；Document (文档)：通常很长，包含丰富的上下文和专业术语
# 新一代的顶级 Embedding 模型在训练时，为了弥合这种长度和语境的巨大差异，引入了前缀指令机制
# 当你标记 text_type="document" 时，模型在底层会用一套参数，把这段长文本压缩成一个信息密度极高的“知识库坐标”
# 当你标记 text_type="query" 时，模型会在你的短问题前面加上一句隐藏指令。这会激活模型的另一种注意力分布，让这个短句子的向量能够精准地飞向与之匹配的超长文档向量附近
# 如果不区分类型（或者全部按同一种类型生成），在面对复杂的长尾提问时，召回率（Recall）会肉眼可见地下降。大厂的 RAG 系统在数据入库和用户检索时，对这一层的隔离是非常严格的