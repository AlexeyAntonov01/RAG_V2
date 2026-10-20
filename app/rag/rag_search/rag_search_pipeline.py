import asyncio

import numpy as np
from FlagEmbedding import BGEM3FlagModel, FlagReranker
from ollama import AsyncClient
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Prefetch, Rrf, RrfQuery, SparseVector

from app.core.config import settings
from app.prompts.main_prompt import MAIN_PROMPT_TEST


class RagSearchPipeline:
    def __init__(
        self,
        embedding_model: BGEM3FlagModel,
        qdrant_client: AsyncQdrantClient,
        collection_name: str,
        ollama_client: AsyncClient,
        reranker: FlagReranker,
    ):

        self.reranker_model = settings.RERANKER_MODEL
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.qdrant_client = qdrant_client
        self.collection_name = collection_name
        self.ollama_client = ollama_client

    async def _prepear_question_vector(self, question: str):

        question_vector = await asyncio.to_thread(
            self.embedding_model.encode,
            sentences=question,
            return_dense=True,
            return_sparse=True,
            batch_size=2,
            max_length=512,
        )

        dense_vector = question_vector.get("dense_vecs")
        sparse_vecs_vector = question_vector.get("lexical_weights")

        if isinstance(dense_vector, np.ndarray):
            dense_list = dense_vector.tolist()
        else:
            dense_list = [float(x) for x in dense_vector]

        sparse_vecs_vector_index = [int(index) for index in sparse_vecs_vector]
        sparse_vecs_vector_value = [float(val) for val in sparse_vecs_vector.values()]

        return dense_list, SparseVector(
            indices=sparse_vecs_vector_index, values=sparse_vecs_vector_value
        )

    async def _search(self, question: str):

        dense_vec, sparse_vec = await self._prepear_question_vector(question)

        candidates = await self._get_candidates(dense_vec, sparse_vec)

        if not candidates:
            return [], []

        rerank_pairs = await self._prepear_payload(
            candidates=candidates, question=question
        )

        reranker_result_score = await asyncio.to_thread(
            self.reranker.compute_score, rerank_pairs
        )

        if isinstance(reranker_result_score, float):
            reranker_result_score = [reranker_result_score]

        combine = list(zip(rerank_pairs, reranker_result_score))

        combine.sort(key=lambda x: x[1], reverse=True)

        sorted_text = [elem[0] for elem in combine]
        sorted_scores = [elem[1] for elem in combine]

        return sorted_text, sorted_scores

    async def _prepear_payload(self, candidates: list, question: str):

        rerank_pairs = []

        for point in candidates:
            payload = point.payload

            document_title = payload.get("document_title", None)
            document_date = payload.get("document_date", None)
            document_summary = payload.get("document_summary", None)
            text = payload.get("text", "")

            enriched_text = [
                f"Тема документа: {document_title}",
                f"Дата документа: {document_date}",
                f"Описание документа: {document_summary}",
                f"Текст чанка: {text}",
            ]

            enriched_text = "\n".join(enriched_text).strip()

            rerank_pairs.append([question, enriched_text])

        return rerank_pairs

    async def _get_candidates(self, dense_vec, sparse_vec):

        response = await self.qdrant_client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                Prefetch(query=dense_vec, using="dense_vector", limit=20),
                Prefetch(query=sparse_vec, using="sparse_vectors", limit=20),
            ],
            query=RrfQuery(rrf=Rrf()),
            limit=10,
            with_payload=True,
        )

        candidates = response.points

        if not candidates:
            return []

        return candidates

    async def generate_llm_answer(self, question: str):

        context_str = await self._filter_and_extract_context(question=question)
        if context_str:
            full_prompt = MAIN_PROMPT_TEST.format(
                context=context_str, question=question
            )

            response = await self.ollama_client.generate(
                model=settings.LLM_MODEL,
                prompt=full_prompt,
                options={"temperature": 0.4, "num_ctx": 8192},
            )

            return response
        return {"Result": "Ничего не найдено"}

    async def _filter_and_extract_context(self, question):

        MAX_CHUNKS = 10

        sorted_text, sorted_scores = await self._search(question)
        context_llm_list = []

        if not sorted_text:
            return ""

        for i, (text, score) in enumerate(zip(sorted_text, sorted_scores)):
            if len(context_llm_list) > MAX_CHUNKS:
                break

            if score < 0:
                break

            if i > 0:
                previos_score = sorted_scores[i - 1]
                if (previos_score - score) > 3.5:
                    break

            context_chunks = text[1]
            context_llm_list.append(context_chunks)

        separator = f"\n\n{'-' * 60}\n\n"
        context_str = separator.join(context_llm_list)

        return context_str
