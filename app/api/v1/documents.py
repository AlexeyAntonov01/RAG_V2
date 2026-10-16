from typing import Annotated

from fastapi import APIRouter, Depends, UploadFile

from app.dependencies import get_rag
from app.rag.rag_manager import RagManager

documents_router = APIRouter(prefix="/documents")


@documents_router.post("")
async def create_document(
    file: UploadFile, rag: Annotated[RagManager, Depends(get_rag)]
):

    result = await rag.upload_file(file)
    return {"result": result}
