from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.core.config import settings
from app.core.minio_client import minio
from app.core.rabbit_client import rabbit
from app.rag.rag_manager import RagManager


@asynccontextmanager
async def lifespan(app: FastAPI):

    rag = await RagManager.from_settings(settings)

    app.state.minio_client = await minio.get_minio_client()
    app.state.rabbit_channel = await rabbit.get_rabbit_channel()

    app.state.rag = rag

    await app.state.rag.vector_store.init_collection()

    yield

    await app.state.rag.vector_store.qdrant_client.close()
    await app.state.rag.ollama_client.close()
    await app.state.minio_client.close_session()
    await app.state.rabbit_channel.close()
