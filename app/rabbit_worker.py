import asyncio

import aio_pika
import httpx
from miniopy_async import Minio

from app.core.config import settings


async def download_file(minio_client, filename: str) -> bytes:
    async with await minio_client.get_object(
        bucket_name="axaptadocuments", object_name=filename
    ) as response:
        file_bytes = await response.read()

    return file_bytes


async def upload_to_api(httpx_client, filename: str, file_bytes: bytes) -> None:
    payload = {"file": (filename, file_bytes, "application/octet-stream")}
    response = await httpx_client.post(
        url="http://app:8000/api/v1/documents/iternal", files=payload
    )
    response.raise_for_status()


async def process_file(minio_client, httpx_client, filename: str) -> None:

    file_bytes = await download_file(minio_client, filename)
    await upload_to_api(httpx_client, filename, file_bytes)
    await minio_client.remove_object(
        bucket_name="axaptadocuments", object_name=filename
    )


async def handle_message(message, minio_client, httpx_client) -> None:
    filename = message.body.decode()
    try:
        await process_file(minio_client, httpx_client, filename)
    except Exception:
        await message.reject(requeue=False)
    else:
        await message.ack()


async def main() -> None:
    minio_client = Minio(
        endpoint=f"{settings.MINIO_HOST}:{settings.MINIO_PORT}",
        access_key=settings.MINIO_USER,
        secret_key=settings.MINIO_PASSWORD,
        secure=False,
    )
    _connection = await aio_pika.connect_robust(
        url=f"amqp://{settings.RABBITMQ_USER}:{settings.RABBITMQ_PASS}@{settings.RABBITMQ_HOST}/"
    )

    async with _connection, httpx.AsyncClient(timeout=800) as httpx_client:
        _channel = await _connection.channel()
        await _channel.set_qos(prefetch_count=1)

        dlx = await _channel.declare_exchange(
            "dlx", aio_pika.ExchangeType.DIRECT, durable=True
        )

        dlq = await _channel.declare_queue("error_tickets.dlq", durable=True)

        await dlq.bind(dlx, routing_key="failed")

        queue = await _channel.declare_queue(
            name=settings.RABBITMQ_QUEUE,
            durable=True,
            auto_delete=False,
            arguments={
                "x-dead-letter-exchange": "dlx",
                "x-dead-letter-routing-key": "failed",
            },
        )

        async with queue.iterator() as queue_iter:
            async for message in queue_iter:
                await handle_message(
                    message=message,
                    minio_client=minio_client,
                    httpx_client=httpx_client,
                )


if __name__ == "__main__":
    asyncio.run(main())
