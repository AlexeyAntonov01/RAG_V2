from app.config import settings
from FlagEmbedding import BGEM3FlagModel,FlagReranker
import numpy as np 
import asyncio
from qdrant_client.models import SparseVector,Prefetch, RrfQuery,Rrf
from qdrant_client import AsyncQdrantClient
from ollama import AsyncClient
from app.config import settings
from app.prompts.main_prompt import MAIN_PROMPT_TEST


class RagSearchPipline:


    def __init__(self,
                 embedding_model:BGEM3FlagModel,
                 qdrand_client:AsyncQdrantClient,
                 collection_name:str,
                 ollama_client:AsyncClient,
                 reranker:FlagReranker):

        self.reranker_model = settings.RERANKER_MODEL
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.qdrand_client = qdrand_client
        self.collection_name = collection_name
        self.ollama_client = ollama_client
    
    async def _prepear_question_vector(self,question:str):

        question_vector = await asyncio.to_thread(self.embedding_model.encode,sentences=question,return_dense=True,return_sparse=True,batch_size=2,max_length=512)

        dense_vector = question_vector.get("dense_vecs")
        sparse_vecs_vector = question_vector.get("lexical_weights")

        if isinstance(dense_vector,np.ndarray):
            dense_list = dense_vector.tolist()
        else:
            dense_list = [float(x) for x in dense_vector]

        sparse_vecs_vector_index = [int(index) for index in sparse_vecs_vector.keys()]
        sparse_vecs_vector_value = [float(val) for val in sparse_vecs_vector.values()]

        return dense_list,SparseVector(indices=sparse_vecs_vector_index,values=sparse_vecs_vector_value)
    
    async def search(self,question:str):

        dense_vec, sparse_vec = await self._prepear_question_vector(question)

        response = await self.qdrand_client.query_points(collection_name=self.collection_name,
                                                   prefetch=[
                                                    Prefetch(query=dense_vec,using="dense_vector",limit=20),
                                                    Prefetch(query=sparse_vec,using="sparse_vectors",limit=20)
                                                   ],
                                                   query=RrfQuery(rrf=Rrf()),
                                                   limit=10,
                                                   with_payload=True
                                                   )
        

        candidates = response.points

        if not candidates:
            return {"result":"Тут этого нет."}

        rerank_pairs = []

        for point in candidates:

            payload = point.payload

            document_title = payload.get("document_title",None)
            document_date = payload.get("document_date",None)
            document_summary = payload.get("document_summary",None)
            text = payload.get("text",'')

            enriched_text = f"""
                            Тема документа:{document_title}"
                            Дата документа:{document_date}
                            Описание документа:{document_summary}
                            Текст чанка:{text}
                            """.strip()
            
            enriched_text = [
                f"Тема документа: {document_title}",
                f"Дата документа: {document_date}",
                f"Описание документа: {document_summary}",
                f"Текст чанка: {text}"
            ]

            
            enriched_text = "\n".join(enriched_text).strip()

            rerank_pairs.append([question,enriched_text])

        reranker_result_score = await asyncio.to_thread(self.reranker.compute_score,rerank_pairs)

        if isinstance(reranker_result_score, float):
            reranker_result_score = [reranker_result_score]

        combine = list(zip(rerank_pairs,reranker_result_score))
        
        combine.sort(key=lambda x: x[1],reverse=True)

        sorted_text = [elem[0] for elem in combine]
        sorted_scores = [elem[1] for elem in combine]

        return sorted_text,sorted_scores
    

    async def generate_llm_answer(self,question:str):

        MAX_CHUNKS = 10

        sorted_text,sorted_scores = await self.search(question)
        context_llm_list = []  

        for i,(text,score) in enumerate(zip(sorted_text,sorted_scores)):
            
            if len(context_llm_list) > MAX_CHUNKS:
                break
            
            if score < 0:
                break;

            if i > 0:

                previos_score = sorted_scores[i-1]
                if (previos_score - score) > 3.5:
                    break


            context_chunks = text[1]
            context_llm_list.append(context_chunks)

        context_str = "\n\n==============================================================\n\n".join(context_llm_list)

        full_prompt = MAIN_PROMPT_TEST.format(context=context_str,question=question)

        response = await self.ollama_client.generate(model=settings.LLM_MODEL,
                                                     prompt=full_prompt,
                                                     options={'temperature': 0.4, "num_ctx": 8192})




        return full_prompt,response



        
