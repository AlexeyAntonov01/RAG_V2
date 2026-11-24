import aio_pika
from aio_pika.exceptions import AMQPError
from fastapi import HTTPException

from app.core.config import settings


class RabbitMQ:
    def __init__(self):

        self._connection: aio_pika.RobustConnection | None = None
        self._channel: aio_pika.RobustChannel | None = None

    async def get_rabbit_channel(self):

        try:
            self._connection = await aio_pika.connect_robust(
                url=f"amqp://{settings.RABBITMQ_USER}:{settings.RABBITMQ_PASS}@{settings.RABBITMQ_HOST}/"
            )

            self._channel = await self._connection.channel()
            await self._channel.declare_queue(
                name=settings.RABBITMQ_QUEUE,
                durable=True,
                arguments={
                    "x-dead-letter-exchange": "dlx",
                    "x-dead-letter-routing-key": "failed",
                },
            )
            return self._channel
        except AMQPError as e:
            raise HTTPException(
                status_code=500, detail=f"Ошибка подключения к rabbit {e}"
            )

    async def publish(
        self, rabbit_channel: aio_pika.abc.AbstractChannel, filename: str
    ):

        try:
            await rabbit_channel.default_exchange.publish(
                message=aio_pika.Message(
                    body=filename.encode(),
                    delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                ),
                routing_key=settings.RABBITMQ_QUEUE,
            )

            return {"Result": f"Документ {filename} отправален в очередь на обработку"}

        except AMQPError as e:
            raise HTTPException(
                status_code=500,
                detail=f"Ошибка при публиковании сообщения в rabbit {e}",
            )


rabbit = RabbitMQ()
