import os
from ollama import AsyncClient
from app.rag.rag_document import DocumentProcessor
from app.rag.chanking.chanking_instructions import ChunkAxaptaInstructions
from app.rag.refiners.refiner import Refiner  
from app.config import settings
from fastapi import UploadFile


class RagManager:


    def __init__(self):

        self.ollama_host = settings.OLLAMA_HOST
        self.client = AsyncClient(host=self.ollama_host)
        self.chunks = ChunkAxaptaInstructions()
        self.refiner = Refiner(ollama_client=self.client)
        self.processor = DocumentProcessor()

    async def upload_file(self, file: UploadFile):

        document_text,docling_doc = await self.processor.get_Document(file)

        refiner_result = await self.refiner.refine(document_text)

        refiner_result.update({

            "docling_doc":docling_doc

        })

        result_chunks,chunks_text = await self.chunks.get_chunks(refiner_result.get("docling_doc"))

        refiner_result.update({"DEBAG":chunks_text})

        return refiner_result