from fastapi import Request

from app.rag.rag_manager import RagManager


async def get_rag(request: Request) -> RagManager:

    return request.app.state.rag
