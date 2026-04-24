import time
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel

# 引入我们刚刚封装好的基础设施
from infra.semantic_cache import SemanticCacheClient

# 全局实例化单例客户端
cache_client = SemanticCacheClient()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    统一的生命周期管理：以后所有基建（Milvus, vLLM连接等）的启动都写在这里
    """
    print("=== EMA-OS 系统启动中 ===")
    await cache_client.init_index()
    # TODO: 未来在这里初始化 Milvus 等其他组件

    yield  # 服务运行中...

    print("=== EMA-OS 系统关闭中 ===")
    await cache_client.close()


# 初始化应用
app = FastAPI(title="EMA-OS API Gateway", lifespan=lifespan)


class ChatRequest(BaseModel):
    query: str


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    """
    现在的路由层变得极其轻量，只负责调度，不关心底层实现细节。
    """
    start_time = time.time()

    # 1. 尝试从语义缓存获取
    cached_response = await cache_client.search(req.query)

    if cached_response:
        elapsed = time.time() - start_time
        return {"source": "redis_cache", "response": cached_response, "cost_time": f"{elapsed:.4f}s"}

    # 2. 缓存未命中，调用大模型 (模拟)
    print("⏳ [LLM 推理] 缓存未命中，呼叫大模型...")
    await asyncio.sleep(2)
    llm_response = f"这是关于 '{req.query}' 的专业解答。(由 vLLM 生成)"

    # 3. 异步写入缓存（其实这一步未来也可以扔进后台任务 BackgroundTasks 中，彻底不阻塞接口返回）
    await cache_client.save(req.query, llm_response)

    elapsed = time.time() - start_time
    return {"source": "llm_generation", "response": llm_response, "cost_time": f"{elapsed:.4f}s"}


if __name__ == "__main__":
    import uvicorn

    # 启动命令也变得更标准了
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)