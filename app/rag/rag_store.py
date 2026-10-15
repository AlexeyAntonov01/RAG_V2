from qdrant_client import AsyncQdrantClient,models
from qdrant_client.models import Distance, VectorParams, SparseVectorParams,PointStruct
from qdrant_client.models import SparseVector,Filter,FieldCondition,MatchValue
import uuid
import numpy as np 

import asyncio

from app.config import settings


class VectorStore:

    def __init__(self,qdrand_client,collection_name):

        self.qdrand_client = qdrand_client
        self.collection_name = collection_name

    async def init_collection(self):

        try:

            qdrand_client_respone = await self.qdrand_client.get_collections()

            collections = [collection for collection in qdrand_client_respone.collections]

            if self.collection_name not in collections:

                await self.qdrand_client.create_collection(

                        self.collection_name,
                        vectors_config= {
                            "dense_vector":VectorParams(
                                size=1024,
                                distance= Distance.COSINE
                            )
                        },
                        sparse_vectors_config={

                            "sparse_vectors": SparseVectorParams()
                            
                        }
                )

        except Exception as e:

            return e


    async def upsert_document_chunks(self,refiner_result,result_chunks):

        try:

            point,filename = await asyncio.to_thread(self._prepare_vectors,refiner_result,result_chunks)

            found_record, _ = await self.qdrand_client.scroll(

                collection_name=self.collection_name,
                scroll_filter= Filter(
                        must= FieldCondition(
                            key="metadatas.filename",
                            match=MatchValue(value=filename)
                        )

                ),
                limit=1,
                with_vectors=False
            )

            # пока ограничил так, не придумал как сделать обновление, потом по хешу можно попробывать
            if point and not found_record:

                await self.qdrand_client.upsert(self.collection_name,point)

                return {"Status":200,"text": "Документ загружен"}
            else:
                return {"Status": 200, "text": "Документ уже существует"}


        except Exception as e:
            return e
    

    def _prepare_vectors(self,refiner_result,result_chunks):

        document_summary = refiner_result.get("summary",None)
        document_title = refiner_result.get("title",None)
        document_date = refiner_result.get("date",None)
        chunk_text = refiner_result.get("chunks_text",None)
        filename = refiner_result.get("filename",None)
        createdatetime = refiner_result.get("createdatetime",None)


        dense_vector = result_chunks.get("dense_vecs")
        sparse_vecs_vector = result_chunks.get("lexical_weights")

        point = []

        for i,chunk in enumerate(chunk_text):

            payload = {

                "document_summary": document_summary,
                "document_title": document_title,
                "document_date": document_date,
                "text":chunk,
                "metadatas":{
                    "filename": filename,
                    "createdatetime":createdatetime,

                }
            }

            dense_vector_current = dense_vector[i]
            if isinstance(dense_vector_current,np.ndarray):
                dense_list = dense_vector_current.tolist()
            else:
                dense_list = [float(x) for x in dense_vector_current]

            sparse_vecs_vector_current = sparse_vecs_vector[i]

            sparse_vecs_vector_index = [int(index) for index in sparse_vecs_vector_current.keys()]
            sparse_vecs_vector_value = [float(val) for val in sparse_vecs_vector_current.values()]

            point.append(
                
                PointStruct(

                    id = str(uuid.uuid4()),
                    vector= {

                        "dense_vector":dense_list,
                        "sparse_vectors": SparseVector(
                            indices=sparse_vecs_vector_index,
                            values=sparse_vecs_vector_value
                        )
                    },
                    payload=payload
                )

            )
        
        return point,filename
        