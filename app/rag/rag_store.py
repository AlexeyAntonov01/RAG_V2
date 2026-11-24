import asyncio
import uuid

import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)


class QdrantException(Exception):
    """
    Docstring для QdrantException
    """


class VectorStore:
    def __init__(self, qdrant_client: AsyncQdrantClient, collection_name):

        self.qdrant_client = qdrant_client
        self.collection_name = collection_name

    async def init_collection(self):

        if not await self.qdrant_client.collection_exists(self.collection_name):
            await self.qdrant_client.create_collection(
                self.collection_name,
                vectors_config={
                    "dense_vector": VectorParams(size=1024, distance=Distance.COSINE)
                },
                sparse_vectors_config={"sparse_vectors": SparseVectorParams()},
            )

    async def upsert_document_chunks(self, ingest_result, result_chunks):

        point, filename = await asyncio.to_thread(
            self._prepare_vectors, ingest_result, result_chunks
        )
        try:
            found_record = await self.find_file(filename=filename)
            if not point:
                raise QdrantException("Нет точек для записи")

            # TODO: Переделать на детерменированый хеш и замену измененых чаков, с удалением мусорных
            if point and not found_record:
                await self.qdrant_client.upsert(self.collection_name, point)
                return {"Status": 200, "text": "Документ загружен"}
            else:
                return {"Status": 200, "text": "Документ уже существует в базе"}

        except (ResponseHandlingException, UnexpectedResponse) as e:
            raise QdrantException(f"Qdrant недоступен: {e}") from e

    def _prepare_vectors(self, ingest_result, result_chunks):

        dense_vector = result_chunks.get("dense_vecs")
        sparse_vecs_vector = result_chunks.get("lexical_weights")

        point = []

        for i, chunk in enumerate(ingest_result.chunks_text):
            payload = {
                "document_summary": ingest_result.summary,
                "document_title": ingest_result.title,
                "document_date": ingest_result.date,
                "text": chunk,
                "metadatas": {
                    "filename": ingest_result.filename,
                    "createdatetime": ingest_result.createdatetime,
                },
            }

            dense_vector_current = dense_vector[i]
            if isinstance(dense_vector_current, np.ndarray):
                dense_list = dense_vector_current.tolist()
            else:
                dense_list = [float(x) for x in dense_vector_current]

            sparse_vecs_vector_current = sparse_vecs_vector[i]

            sparse_vecs_vector_index = [
                int(index) for index in sparse_vecs_vector_current
            ]
            sparse_vecs_vector_value = [
                float(val) for val in sparse_vecs_vector_current.values()
            ]

            point.append(
                PointStruct(
                    id=str(uuid.uuid5(namespace=uuid.NAMESPACE_URL, name=chunk)),
                    vector={
                        "dense_vector": dense_list,
                        "sparse_vectors": SparseVector(
                            indices=sparse_vecs_vector_index,
                            values=sparse_vecs_vector_value,
                        ),
                    },
                    payload=payload,
                )
            )

        return point, ingest_result.filename

    async def find_file(self, filename: str):

        response, _ = await self.qdrant_client.scroll(
            collection_name=self.collection_name,
            scroll_filter=Filter(
                must=FieldCondition(
                    key="metadatas.filename", match=MatchValue(value=filename)
                )
            ),
            limit=1,
            with_vectors=False,
        )

        return response
