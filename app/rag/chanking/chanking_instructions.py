from .chanking_abc import Chank
import asyncio
from FlagEmbedding import BGEM3FlagModel
from app.config import settings
from docling.chunking import HybridChunker


class ChunkAxaptaInstructions(Chank):


    def __init__(self):

        self.embedding_model = BGEM3FlagModel(settings.EMBEDDNIG_MODEL, use_fp16=False)
        self.chunker = HybridChunker(tokenizer=settings.EMBEDDNIG_MODEL,max_tokens = 512,merge_peers=True)

    def _calculate_chunks(self,docling_doc):

        chunks_enumerator = self.chunker.chunk(docling_doc)

        chunks_text = [chunk.text for chunk in chunks_enumerator if chunk.text.strip()]
        result_chinking = self.embedding_model.encode(sentences=chunks_text,return_dense=True,return_sparse=True,batch_size=2)
        
        return result_chinking,chunks_text

    async def get_chunks(self,docling_doc):

        try:
            result_chinking,chunks_text = await asyncio.to_thread(self._calculate_chunks,docling_doc)
        
        except Exception as e:
            return e

        return result_chinking,chunks_text