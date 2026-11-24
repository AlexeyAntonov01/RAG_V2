import json

from FlagEmbedding import BGEM3FlagModel, FlagReranker
from ollama import AsyncClient
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient

from app.core.config import settings
from app.prompts.main_prompt import MAIN_PROMPT_AGENT
from app.rag.rag_search.rag_search_base import RagSearchPipelineBase


class RagSearchPipelineAgent(RagSearchPipelineBase):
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

        self.tool = [
            {
                "type": "function",
                "function": {
                    "name": "search_knowledge_base",
                    "description": (
                        "Ищет в внутренней базе знаний (RAG) ответ на вопрос пользователя, "
                        "заданный на естественном языке, и возвращает релевантные фрагменты документов. "
                        "Используй этот инструмент всегда, когда пользователь задаёт фактический вопрос, "
                        "ответ на который может содержаться в сохранённых документах. "
                        "Инструмент возвращает ОДНУ строку: наиболее релевантные текстовые фрагменты, "
                        "склеенные через разделитель из дефисов, в порядке убывания релевантности. "
                        "Если ничего подходящего не найдено — возвращается ответ: Ничего не найдено. "
                        "НЕ используй для светской беседы и вопросов, не требующих поиска по документам."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "question": {
                                "type": "string",
                                "description": (
                                    "Вопрос пользователя на естественном языке."
                                ),
                            }
                        },
                        "required": ["question"],
                        "additionalProperties": False,
                    },
                },
            }
        ]

        self.tool_map = {"search_knowledge_base": self.search_knowledge_base}

    async def search_knowledge_base(self, question: str) -> str:

        try:
            context_str = await self._filter_and_extract_context(
                question=question, max_chunks=30
            )

            if context_str:
                return context_str

        except Exception as e:
            return f"Ошибка поиска: {e}"

        return "Ничего не найдено"

    async def agent_generate(self, question: str, max_inter: int = 5):

        messages = [
            {"role": "system", "content": MAIN_PROMPT_AGENT},
            {"role": "user", "content": question},
        ]

        print("Новый запрос", flush=True)
        for i in range(max_inter):
            isLast = i == max_inter - 1

            response = await self.openaio_client.chat.completions.create(
                messages=messages,
                model=settings.OPENAI_MODEL,
                tools=self.tool,
                tool_choice="none" if isLast else "auto",
            )
            print(f"Итерация {i}", flush=True)

            msg = response.choices[0].message

            if not msg.tool_calls:
                print(messages, flush=True)

                return msg.content

            messages.append(msg)

            for call_func in msg.tool_calls:
                func = self.tool_map.get(call_func.function.name, None)

                if not func:
                    answer = f"Неизвестный инструмент: {call_func.function.name}"
                else:
                    try:
                        args = json.loads(call_func.function.arguments or "{}")
                        print("Вызов функции агентом", flush=True)
                        answer = await func(**args)
                        print("Ответ функции агентом", flush=True)

                    except Exception as e:
                        answer = f"Ошибка: {e}"

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_func.id,
                        "content": str(answer),
                    }
                )

        return f"Превышен лимит итераций агента: {max_inter}"
