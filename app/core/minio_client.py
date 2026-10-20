import io

from fastapi import HTTPException
from miniopy_async import Minio

from app.core.config import settings


class MiniO:
    def __init__(self, backet="axaptadocuments"):
        self.backet = backet

    async def get_minio_client(self):

        minio_client = Minio(
            endpoint=f"{settings.MINIO_HOST}:{settings.MINIO_PORT}",
            access_key=settings.MINIO_USER,
            secret_key=settings.MINIO_PASSWORD,
            secure=False,
        )

        return minio_client

    async def preprear(self, file):
        filename = file.filename
        file_bytes = await file.read()
        return filename, file_bytes

    async def upload_file_mimio(self, filename, data, minio_client):

        try:
            await minio_client.put_object(
                bucket_name=self.backet,
                object_name=filename,
                data=io.BytesIO(data),
                length=len(data),
            )

            return {"MiniO": "Файл успешно загружен"}

        except Exception as e:
            raise HTTPException(
                status_code=500, detail=f"Ошибка при загрузке файла в MiniO: {e}"
            )


minio = MiniO()
