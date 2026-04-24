# test_data_pipeline.py
import asyncio
import os
from data_pipeline.etl_pipeline import AsyncDataETL
from data_pipeline.semantic_chunker import MultimodalSemanticChunker

async def test_chunker():
    print("=== 测试 Semantic Chunker ===")
    sample_md = """
        # 一级标题
        这是正文段落。
        
        ## 二级标题
        这里是二级标题下的内容。
        | 列1 | 列2 |
        | --- | --- |
        | A   | B   |
        """
    chunker = MultimodalSemanticChunker(max_chunk_size=50, overlap_lines=1)
    chunks = chunker.chunk_markdown(sample_md, {"source_file": "test.md"})
    for c in chunks:
        print(c)

async def test_etl():
    print("=== 测试 AsyncDataETL ===")
    etl = AsyncDataETL()
    await etl.init_db()

    test_pdf = "data_pipeline/test_sample.pdf"
    if not os.path.exists(test_pdf):
        print(f"测试 PDF 文件不存在：{test_pdf}")
        return

    await etl.process_pdf(test_pdf)
    await etl.close()

if __name__ == "__main__":
    asyncio.run(test_chunker())
    asyncio.run(test_etl())