from ollama import AsyncClient
from app.rag.rag_document import DocumentProcessor
from app.rag.chanking.chanking_instructions import ChunkAxaptaInstructions
from app.rag.refiners.refiner import Refiner  
from fastapi import UploadFile
from app.rag.rag_store import VectorStore
from datetime import datetime
from app.rag.rag_search.rag_search_pipline import RagSearchPipline
from FlagEmbedding import BGEM3FlagModel,FlagReranker
from docling.chunking import HybridChunker
from qdrant_client import AsyncQdrantClient




class RagManager:


    def __init__(self,
                 ollama_host:str,
                 ollama_client:AsyncClient,
                 embedding_model:BGEM3FlagModel,
                 chunker:HybridChunker,
                 qdrand_client:AsyncQdrantClient,
                 collection_name:str,
                 reranker:FlagReranker):

        self.ollama_host = ollama_host
        self.ollama_client = ollama_client
        self.chunks = ChunkAxaptaInstructions(embedding_model,chunker)
        self.refiner = Refiner(ollama_client=self.ollama_client)
        self.processor = DocumentProcessor()
        self.vector_store = VectorStore(qdrand_client,collection_name)
        self.search_pipline = RagSearchPipline(embedding_model=embedding_model,
                                               qdrand_client=qdrand_client,
                                               collection_name=collection_name,
                                               ollama_client=self.ollama_client,
                                               reranker=reranker)

    async def upload_file(self, file: UploadFile):

        document_text,docling_doc = await self.processor.get_Document(file)

        refiner_result = await self.refiner.refine(document_text)

        refiner_result.update({

            "docling_doc":docling_doc

        })

        result_chunks,chunks_text = await self.chunks.get_chunks(refiner_result.get("docling_doc"))

        refiner_result.update({"chunks_text":chunks_text,"filename":file.filename,"createdatetime": datetime.now()})

        qdrand_answer = await self.vector_store.upsert_document_chunks(refiner_result,result_chunks)

        return refiner_result,qdrand_answer
    

    async def ask(self,question:str):

        full_prompt,response_result = await self.search_pipline.generate_llm_answer(question)

        return full_prompt,response_result