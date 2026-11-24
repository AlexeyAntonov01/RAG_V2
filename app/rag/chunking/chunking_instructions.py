import asyncio

from docling.chunking import HybridChunker
from FlagEmbedding import BGEM3FlagModel

from .chunking_abc import Chunk


class ChunkingError(Exception):
    """
    Docstring для ChunkingError
    """

    status_code = 503


class ChunkEncodeError(Exception):
    """
    Docstring для ChunkEncodeError
    """

    status_code = 503


class ChunkAxaptaInstructions(Chunk):
    def __init__(self, embedding_model: BGEM3FlagModel, chunker: HybridChunker):

        self.embedding_model = embedding_model
        self.chunker = chunker

    def _calculate_chunks(self, docling_doc):

        try:
            chunks_enumerator = self.chunker.chunk(docling_doc)
        except Exception as e:
            raise ChunkingError("Ошибка при чанковании файла docling") from e

        chunks_text = [chunk.text for chunk in chunks_enumerator if chunk.text.strip()]

        try:
            result_chinking = self.embedding_model.encode(
                sentences=chunks_text,
                return_dense=True,
                return_sparse=True,
                batch_size=2,
            )
        except Exception as e:
            raise ChunkEncodeError("Ошибка при работе модели эмбеддингов") from e

        return result_chinking, chunks_text

    async def get_chunks(self, docling_doc):

        result_chinking, chunks_text = await asyncio.to_thread(
            self._calculate_chunks, docling_doc
        )

        return result_chinking, chunks_text
