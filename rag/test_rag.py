import asyncio

from rag.advenced_rag import AdvancedRAG

async def main():
    rag = AdvancedRAG()
    await rag.init()
    query = "什么是多智能体共识？"
    results = await rag.run(query, enable_query_transform=True)

if __name__ == "__main__":
    asyncio.run(main())