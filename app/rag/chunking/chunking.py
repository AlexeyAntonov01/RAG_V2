from app.rag.chunking.chunking_abc import Chunk
from app.rag.chunking.chunking_instructions import ChunkAxaptaInstructions
from app.rag.schemas import DocuType


class ChunkProccessor(Chunk):
    def __init__(self, embedding_model, chunker):

        self.chunk_map = {
            "Axapta": ChunkAxaptaInstructions(embedding_model, chunker),
        }

    async def get_chunks(self, docling_doc, docu_type: DocuType):

        if docu_type.type in self.chunk_map:
            chunk_type = self.chunk_map.get(docu_type.type)

            return await chunk_type.get_chunks(docling_doc)
        return {"Warning": "Данный тип обработки не поддерживается"}
