from typing import Annotated

from aio_pika.abc import AbstractChannel
from fastapi import APIRouter, Depends, File, UploadFile
from miniopy_async import Minio

from app.core.minio_client import minio
from app.core.rabbit_client import rabbit
from app.dependencies import get_minio_client, get_rabbit_client, get_rag
from app.rag.rag_manager import RagManager

documents_router = APIRouter(prefix="/api/v1/documents")


@documents_router.post("")
async def create_document(
    file: UploadFile,
    minio_client: Annotated[Minio, Depends(get_minio_client)],
    rabbit_channel: Annotated[AbstractChannel, Depends(get_rabbit_client)],
    rag: Annotated[RagManager, Depends(get_rag)],
):

    filename, file_bytes = await minio.preprear(file)
    search_file = await rag.vector_store.find_file(filename=filename)

    if search_file:
        return {"Info": "Файл уже есть в базе знаний!"}

    await minio.upload_file_mimio(
        filename=filename, data=file_bytes, minio_client=minio_client
    )

    result = await rabbit.publish(rabbit_channel=rabbit_channel, filename=filename)

    return {"result": result}


@documents_router.post("/iternal")
async def _proccess_file(
    file: Annotated[UploadFile, File(...)], rag: Annotated[RagManager, Depends(get_rag)]
):
    filename = file.filename
    file_bytes = await file.read()
    response = await rag.upload_file(filename, file_bytes)

    return response
