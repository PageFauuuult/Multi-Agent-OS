import os
import asyncio
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.thread import ThreadPoolExecutor
from typing import List, Dict, Any
from core.config import app_config
from pymilvus import MilvusClient
from docling.document_converter import DocumentConverter
from data_pipeline.semantic_chunker import MultimodalSemanticChunker
from infra.embedding_client import AsyncEmbeddingClient

# --- Docling 解析 ---
# 利用视觉解析模型把非结构化文件转成结构化文件（真实的 PDF 包含双栏排版、图片、跨页表格）
# 注意，要放到进程池的方法是不能写进类的，因为类成员函数有一个参数 self，系统会试图将整个类全部发给工作进程
def _extract_and_chunk(file_path: str) -> List[Dict[str, Any]]:
    """ 进程池任务：1. Docling 提取 Markdown； 2. 状态机分块算法 """
    # 1. 初始化文档转换引擎：DocumentConverter 是 Docling 的核心大脑，它高度封装了版面分析、表格识别等模型。
    print("init DocumentConverter...")
    converter = DocumentConverter()

    # 2. 执行智能文档解析
    print("convert Markdown...")
    result = converter.convert(file_path)   # 读取 PDF 字节流，利用模型将其解构成结构化对象。它自动剥离页眉页脚的干扰，按照人类的阅读顺序把双栏文本理顺。

    # 3. 降维并导出高保真 Markdown
    print("export to markdown...")
    md_text = result.document.export_to_markdown()  # 把复杂的内存对象转换为 Markdown 格式字符串，非常利于大模型 Embedding 和生成

    # 4. 组装基础来源元数据
    source_meta = {
        "source_file": os.path.basename(file_path),
        "parser": "docling"  # 记录一下当前块是由 Docling 引擎解析的
    }

    # 5. 调用多模态智能分块器
    print("multimodel semantic chunking...")
    chunker = MultimodalSemanticChunker(max_chunk_size=1000, overlap_lines=2)
    chunks = chunker.chunk_markdown(md_text, source_meta)
    return chunks

# --- 3. 主干 ETL 编排逻辑 ---
class AsyncDataETL:
    """
    `etl_pipeline.py` 是离线 ETL 主编排模块，负责把 PDF 文档处理成可检索的向量化知识块。其主流程包括：
        1. 调用 Docling 将 PDF 解析为 Markdown；
        2. 调用语义分块器将 Markdown 切分为结构化 chunk；
        3. 异步批量调用 Embedding 接口生成向量；
        4. 将 chunk 文本、向量及元数据写入 Milvus。
    """
    def __init__(self,
                 max_workers: int = 2,
                 embedding_client: AsyncEmbeddingClient | None = None
                 ):
        self._db_path = app_config.get("milvus", "db_path")
        self._client = MilvusClient(uri=self._db_path)
        # 传入本地文件路径，自动开启 Milvus Lite 模式
        self._collection_name = app_config.get("milvus", "collection_name")
        self._max_workers = max_workers
        self._embedding_client = embedding_client

        # 因为 MinerU 的模型推理是 CPU 密集型任务，必须申请进程池，避免由于 GIL 而卡死整个进程
        self._process_pool = ProcessPoolExecutor(max_workers=self._max_workers)
        # 线程池：专门用于包装 Milvus 的同步 I/O 操作，防止阻塞事件循环
        self._thread_pool = ThreadPoolExecutor(max_workers=self._max_workers)

    async def init_db(self):
        """ 异步初始化 Milvus 集合 """
        loop = asyncio.get_running_loop()       # 获取 asyncio 程序的核心的实例，实际上就是一个事件循环
        await loop.run_in_executor(self._thread_pool, self._create_collection_sync)      # 将一个同步任务放到线程池中运行

    async def close(self):
        """ 释放线程池、进程池和数据库连接 """
        print("[ETL] 正在关闭 ETL 管道资源...")
        self._process_pool.shutdown(wait=True)
        self._thread_pool.shutdown(wait=True)
        self._client.close()

    async def process_pdf(self, file_path: str):
        """
            该函数是 AsyncDataETL 的主干函数，完成单个 PDF 的端到端处理
              1. 用线程池将单个 PDF 文件解析为 Markdown 格式并执行语义分块；
              2. 异步计算所有 chunks 的向量；
              3. 组装 Milvus 插入数据；
              4. 通过线程池写入 Milvus。
        """
        loop = asyncio.get_running_loop()

        # 1. 进程池提取文本
        print("extract and chunk...")
        chunks = await loop.run_in_executor(self._process_pool, _extract_and_chunk, file_path)
        if not chunks:
            print(f"[ETL] 警告：{file_path} 未提取到有效内容。")
            return
        print(f"[ETL] {file_path} 解析完成，提取了 {len(chunks)} 个数据块")

        # 2. 异步计算向量
        print("embedding...")
        texts = [chunk["text"] for chunk in chunks]
        embeddings = await self._embedding_client.embed_batch(texts, text_type="document", batch_size=5)

        # 3. 构建 Milvus 插入格式
        print("create Milvus insert...")
        # Milvus 期望的是一个字典列表 (List[Dict])
        data_to_insert = []
        # zip() 是 Python 的内置函数，它的作用把两个（或多个）列表里的元素，一对一地拼接成一个个元组
        for chunk, vector in zip(chunks, embeddings):
            row = {
                "id": chunk["chunk_id"],
                "vector": vector,
                "text": chunk["text"],  # 原文作为动态字段存入
            }
            # 所有额外的元数据用 row.update() 直接平铺在字典 JSON 中
            row.update(chunk["metadata"])
            data_to_insert.append(row)

        # 4. 线程池写入 Milvus (I/O Bound)
        print("insert to Milvus ...")
        # client.insert(...) 是 pymilvus 提供的一个核心写方法，
        # 它将前面打包好的 data_to_insert（一个包含了 UUID、向量数组、原始文本以及各种 Metadata 的字典列表），一次性持久化写入到 Milvus 数据库的指定集合（表）中。
        # 这是一个标准的同步 I/O 阻塞操作。调用它时，底层会通过网络（或向本地文件系统）发送写入请求，然后线程必须原地停下来，等待数据库确认数据已成功落盘或写入内存，并返回插入结果（如成功插入了几条数据）。
        insert_res = await loop.run_in_executor(
            self._thread_pool,
            # loop.run_in_executor() 的第二个参数必须是一个可调用对象，如果直接传入 client.insert()，系统会直接在主线程计算这个函数的结果，并把结果传给事件循环，所以要将其包装为一个 lambda
            # 这是因为，Python（以及大多数编程语言）在处理函数调用时会采取贪婪求值策略，即在准备执行外层的函数之前，它必须先计算出所有传入参数的值
            lambda: self._client.insert(collection_name=self._collection_name, data=data_to_insert)
        )
        print(f"[DB] {insert_res['insert_count']} 个向量已成功写入 {self._collection_name}")

    def _create_collection_sync(self):
        """同步的 Milvus 集合创建逻辑"""
        # 判断是否已存在 Milvus 集合
        if self._client.has_collection(self._collection_name):
            print(f"[DB] 集合 {self._collection_name} 已存在，跳过创建。")
            return

        # 建立一个 Milvus 表
        # 不同文档的元数据是不同的，元数据极其多变和不可控。enable_dynamic_field=True 能让 Milvus 具有非结构化数据库的特性，
        # 除了硬性要求的字段外，可以添加任何名称、任何类型的额外字段
        self._client.create_collection(
            collection_name=self._collection_name,
            dimension=1024,         # 向量维度，需与 Embedding 模型匹配
            metric_type="COSINE",
            id_type="string",
            max_length=64,      # UUID 长度为 36，64 绰绰有余
            enable_dynamic_field=True
        )
        print(f"[DB] 集合 {self._collection_name} 创建成功 (Milvus Lite 引擎)")