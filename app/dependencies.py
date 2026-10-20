from fastapi import Request
from miniopy_async import Minio

from app.rag.rag_manager import RagManager


async def get_rag(request: Request) -> RagManager:

    return request.app.state.rag


async def get_minio_client(request: Request) -> Minio:

    return request.app.state.minio_client


async def get_rabbit_client(request: Request):

    return request.app.state.rabbit_channel
