from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.rag.rag_manager import RagManager


@asynccontextmanager
async def lifespan(app: FastAPI):

    rag = RagManager.from_settings(settings)

    app.state.rag = rag

    await app.state.rag.vector_store.init_collection()

    yield

    await app.state.rag.vector_store.qdrant_client.close()
    await app.state.rag.ollama_client.close()
