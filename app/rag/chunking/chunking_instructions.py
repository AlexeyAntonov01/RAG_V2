import asyncio

from docling.chunking import HybridChunker
from FlagEmbedding import BGEM3FlagModel

from .chunking_abc import Chunk


class ChunkAxaptaInstructions(Chunk):
    def __init__(self, embedding_model: BGEM3FlagModel, chunker: HybridChunker):

        self.embedding_model = embedding_model
        self.chunker = chunker

    def _calculate_chunks(self, docling_doc):

        chunks_enumerator = self.chunker.chunk(docling_doc)

        chunks_text = [chunk.text for chunk in chunks_enumerator if chunk.text.strip()]
        result_chinking = self.embedding_model.encode(
            sentences=chunks_text, return_dense=True, return_sparse=True, batch_size=2
        )

        return result_chinking, chunks_text

    async def get_chunks(self, docling_doc):

        result_chinking, chunks_text = await asyncio.to_thread(
            self._calculate_chunks, docling_doc
        )

        return result_chinking, chunks_text
