from datetime import datetime

from docling.chunking import HybridChunker
from FlagEmbedding import BGEM3FlagModel, FlagReranker
from ollama import AsyncClient
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from app.rag.chunking.chunking import ChunkProccessor
from app.rag.rag_document import DocumentProcessor
from app.rag.rag_search.rag_search_agent import RagSearchPipelineAgent
from app.rag.rag_search.rag_search_pipeline import RagSearchPipeline
from app.rag.rag_store import VectorStore
from app.rag.refiners.refiner import Refiner
from app.rag.schemas import DocuType, IngestResult


class RagManager:
    def __init__(
        self,
        ollama_host: str,
        ollama_client: AsyncClient,
        embedding_model: BGEM3FlagModel,
        chunker: HybridChunker,
        qdrant_client: AsyncQdrantClient,
        collection_name: str,
        reranker: FlagReranker,
        openai_client: AsyncOpenAI,
    ):

        self.ollama_host = ollama_host
        self.ollama_client = ollama_client
        self.chunks = ChunkProccessor(embedding_model, chunker)
        self.refiner = Refiner(
            ollama_client=self.ollama_client, openai_client=openai_client
        )
        self.processor = DocumentProcessor()
        self.vector_store = VectorStore(qdrant_client, collection_name)
        self.search_pipeline = RagSearchPipeline(
            embedding_model=embedding_model,
            qdrant_client=qdrant_client,
            collection_name=collection_name,
            ollama_client=self.ollama_client,
            reranker=reranker,
            openaio_client=openai_client,
        )

        self.search_pipeline_agent = RagSearchPipelineAgent(
            embedding_model=embedding_model,
            qdrant_client=qdrant_client,
            collection_name=collection_name,
            ollama_client=self.ollama_client,
            reranker=reranker,
            openaio_client=openai_client,
        )

    @classmethod
    async def from_settings(cls, settings) -> "RagManager":

        ollama_host = settings.OLLAMA_HOST

        ollama_client = AsyncClient(host=ollama_host)

        embedding_model = BGEM3FlagModel(settings.EMBEDDNIG_MODEL, use_fp16=True)

        chunker = HybridChunker(
            tokenizer=settings.EMBEDDNIG_MODEL, max_tokens=512, merge_peers=True
        )

        qdrant_client = AsyncQdrantClient(
            host=settings.QDRANT_HOST, port=settings.QDRANT_PORT
        )

        collection_name = settings.COLLECTION_NAME

        reranker = FlagReranker(
            model_name_or_path=settings.RERANKER_MODEL,
            use_fp16=True,
        )

        openai_client = AsyncOpenAI(
            api_key=settings.OPENAI_API,
            base_url="https://openrouter.ai/api/v1",
        )

        return cls(
            ollama_host=ollama_host,
            ollama_client=ollama_client,
            embedding_model=embedding_model,
            chunker=chunker,
            qdrant_client=qdrant_client,
            collection_name=collection_name,
            reranker=reranker,
            openai_client=openai_client,
        )

    async def upload_file(self, filename: str, file_bytes: bytes):

        document_text, docling_doc = await self.processor.get_Document(
            file_name=filename, file_bytes=file_bytes
        )

        refined = await self.refiner.refine(document_text)

        result_chunks, chunks_text = await self.chunks.get_chunks(
            docling_doc, docu_type=DocuType(type="Axapta")
        )

        ingest_result = IngestResult(
            title=refined.get("title"),
            date=refined.get("date"),
            summary=refined.get("summary"),
            chunks_text=chunks_text,
            filename=filename,
            createdatetime=datetime.now(),
        )

        qdrant_answer = await self.vector_store.upsert_document_chunks(
            ingest_result, result_chunks
        )

        return qdrant_answer

    async def ask(self, question: str):

        response_result = await self.search_pipeline.generate_llm_answer(question)

        return response_result

    async def ask_agent(self, question: str):

        response_result = await self.search_pipeline_agent.agent_generate(question)

        return response_result
