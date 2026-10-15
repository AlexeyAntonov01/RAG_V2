from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.rag.rag_manager import RagManager
from app.config import settings
from ollama import AsyncClient
from FlagEmbedding import BGEM3FlagModel,FlagReranker
from docling.chunking import HybridChunker
from qdrant_client import AsyncQdrantClient


@asynccontextmanager
async def lifespan(app: FastAPI):


    try:

        ollama_host = settings.OLLAMA_HOST
        ollama_client = AsyncClient(host=ollama_host)
        embedding_model = BGEM3FlagModel(settings.EMBEDDNIG_MODEL, use_fp16=False)
        chunker = HybridChunker(tokenizer=settings.EMBEDDNIG_MODEL,max_tokens = 512,merge_peers=True)
        qdrant_client = AsyncQdrantClient(host=settings.QDRANT_HOST,port=settings.QDRANT_PORT)
        collection_name = settings.COLLECTION_NAME
        reranker = FlagReranker(model_name_or_path=settings.RERANKER_MODEL,use_fp16=True)

        rag = RagManager(ollama_host,ollama_client,embedding_model,chunker,qdrant_client,collection_name,reranker)
        app.state.rag = rag
        await app.state.rag.vector_store.init_collection()

    except Exception as e:
       
        raise e

    yield

    await ollama_client.close()
    await qdrant_client.close()
    
    
