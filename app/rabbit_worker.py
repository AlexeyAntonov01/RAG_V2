import asyncio
import time

import aio_pika
import httpx
from aio_pika.exceptions import AMQPError
from miniopy_async import Minio

from app.core.config import settings


async def single_worker():

    minio_client = Minio(
        endpoint=f"{settings.MINIO_HOST}:{settings.MINIO_PORT}",
        access_key=settings.MINIO_USER,
        secret_key=settings.MINIO_PASSWORD,
        secure=False,
    )

    try:
        _connection = await aio_pika.connect_robust(
            url=f"amqp://{settings.RABBITMQ_USER}:{settings.RABBITMQ_PASS}@{settings.RABBITMQ_HOST}/"
        )
        async with _connection, httpx.AsyncClient() as httpx_client:
            _channel = await _connection.channel()
            await _channel.set_qos(prefetch_count=1)
            queue = await _channel.declare_queue(
                name=settings.RABBITMQ_QUEUE, durable=True, auto_delete=False
            )

            async with queue.iterator() as queue_iter:
                async for message in queue_iter:
                    async with message.process():
                        filename = message.body.decode()

                        async with await minio_client.get_object(
                            bucket_name="axaptadocuments", object_name=filename
                        ) as response:
                            file_bytes = await response.read()

                            await request_file(filename, file_bytes, httpx_client)

    except AMQPError as e:
        print(f"Критическая ошибка RabbitMQ в воркере: {e}", flush=True)
        raise


async def request_file(filename, file_bytes, httpx_client: httpx.AsyncClient):

    payload = {"file": (filename, file_bytes, "application/octet-stream")}
    response = await httpx_client.post(
        url="http://app:8000/api/v1/documents/upload", files=payload, timeout=None
    )
    print(response.status_code, flush=True)


if __name__ == "__main__":
    time.sleep(15)
    asyncio.run(single_worker())
