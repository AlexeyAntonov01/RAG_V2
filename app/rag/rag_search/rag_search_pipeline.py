from FlagEmbedding import BGEM3FlagModel, FlagReranker
from ollama import AsyncClient
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from app.core.config import settings
from app.prompts.main_prompt import MAIN_PROMPT_TEST
from app.rag.rag_search.rag_search_base import RagSearchPipelineBase


class RagSearchPipeline(RagSearchPipelineBase):
    def __init__(
        self,
        embedding_model: BGEM3FlagModel,
        qdrant_client: AsyncQdrantClient,
        collection_name: str,
        ollama_client: AsyncClient,
        reranker: FlagReranker,
        openaio_client: AsyncOpenAI = None,
    ):

        super().__init__(
            embedding_model=embedding_model,
            reranker=reranker,
            qdrant_client=qdrant_client,
            collection_name=collection_name,
        )

        self.ollama_client = ollama_client
        self.openaio_client = openaio_client

    async def generate_llm_answer(self, question: str):

        print("Погдготовка к LLM", flush=True)
        context_str = await self._filter_and_extract_context(
            question=question, max_chunks=30
        )
        if context_str:
            full_prompt = MAIN_PROMPT_TEST.format(
                context=context_str, question=question
            )

            # response = await self.ollama_client.generate(
            #    model=settings.LLM_MODEL,
            #    prompt=full_prompt,
            #    options={"temperature": 0.4, "num_ctx": 8192},
            # )
            print("Отправка в LLM", flush=True)

            response = await self.openaio_client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[{"role": "user", "content": full_prompt}],
                temperature=0.2,
            )
            print("Ответ от LLM", flush=True)

            return response.choices[0].message.content

            # return response
        return {"Result": "Ничего не найдено"}
