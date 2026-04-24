# test_infra.py
import asyncio
from infra.llm_client import AsyncLLMClient
from infra.semantic_cache import SemanticCacheClient
from infra.vector_store import MilvusVectorStore

async def test_llm_client():
    print("=== 测试 LLM Client ===")
    client = AsyncLLMClient()
    result = await client.generate("用一句话解释什么是异步编程？")
    print("LLM 输出:", result)

async def test_semantic_cache():
    print("=== 测试 Semantic Cache ===")
    cache = SemanticCacheClient()
    await cache.init_index()
    await cache.save_to_cache("测试问题", "测试答案")
    res = await cache.search("测试问题")
    print("Cache 命中结果:", res)
    await cache.close()

async def test_vector_store():
    print("=== 测试 MilvusVectorStore ===")
    store = MilvusVectorStore(db_path="data_pipeline/ema_os_local.db", collection_name="ema_docs")
    await store.connect()
    info = await store.describe_collection()
    print("Collection 描述:", info)
    await store.close()

if __name__ == "__main__":
    #asyncio.run(test_llm_client())
    #asyncio.run(test_semantic_cache())
    asyncio.run(test_vector_store())