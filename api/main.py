# api/main.py
import asyncio
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from redis.asyncio import Redis
from aiokafka import AIOKafkaProducer
import json
import os

app = FastAPI(title="EMA-OS Data ETL API")

# 全局客户端实例
redis_client: Redis = None
kafka_producer: AIOKafkaProducer = None

# Kafka 配置
KAFKA_BOOTSTRAP_SERVERS = "localhost:9092"
KAFKA_TOPIC = "pdf_parsing_tasks"


@asynccontextmanager("startup")
async def lifespan():
    """系统启动时初始化 Redis 和 Kafka 客户端"""
    global redis_client, kafka_producer

    # 初始化 Redis
    redis_client = Redis(host='localhost', port=6379, decode_responses=True)

    # 初始化 Kafka 异步生产者
    kafka_producer = AIOKafkaProducer(
        bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )
    await kafka_producer.start()
    print("[API] Redis 和 Kafka 生产者已连接")

    yield

    """系统关闭时优雅释放资源"""
    await kafka_producer.stop()
    await redis_client.close()


@app.post("/api/v1/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    非阻塞上传接口：接收文件 -> 存本地 -> 写入Redis状态 -> 发送Kafka事件 -> 立即返回
    """
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="只支持 PDF 文件")

    task_id = str(uuid.uuid4())

    # 1. 模拟将文件存入分布式存储 (如 MinIO/S3)，这里为了演示存入本地临时目录
    os.makedirs("/tmp/ema_docs", exist_ok=True)
    file_path = f"/tmp/ema_docs/{task_id}_{file.filename}"
    with open(file_path, "wb") as buffer:
        buffer.write(await file.read())

    # 2. 在 Redis 中初始化任务状态，设置过期时间(例如24小时)
    await redis_client.setex(
        f"task:{task_id}",
        86400,
        json.dumps({"status": "PENDING", "filename": file.filename, "progress": 0})
    )

    # 3. 构建消息体并发送至 Kafka
    message = {
        "task_id": task_id,
        "file_path": file_path,
        "filename": file.filename
    }
    await kafka_producer.send_and_wait(KAFKA_TOPIC, value=message)
    print(f"[API] 任务 {task_id} 已推送至 Kafka")

    # 4. 立即响应客户端 (HTTP 202)
    return {"task_id": task_id, "status": "PENDING", "message": "文件已接收，后台解析中"}


@app.get("/api/v1/documents/status/{task_id}")
async def get_task_status(task_id: str):
    """客户端轮询接口：直接穿透到 Redis 查询状态，极速响应"""
    task_data = await redis_client.get(f"task:{task_id}")
    if not task_data:
        raise HTTPException(status_code=404, detail="任务不存在或已过期")

    return json.loads(task_data)