import json

import httpx
import ollama
import openai
from ollama import AsyncClient
from openai import AsyncOpenAI

from app.core.config import settings
from app.prompts.refiner_json import REFINER_JSON_PROMPT


class RefinerBadResponseError(Exception):
    """
    Docstring для RefinerBadResponseError
    """

    status_code = 422


class RefinerConnectionError(Exception):
    """
    Docstring для RefinerConnectionError
    """

    status_code = 503


class RefinerOllamaError(Exception):
    """
    Docstring для RefinerOllamaError
    """

    status_code = 502


class Refiner:
    def __init__(self, ollama_client: AsyncClient, openai_client: AsyncOpenAI = None):

        self.ollama_client = ollama_client
        self.openai_client = openai_client

    async def refine(self, text: str):

        prompt = f"{REFINER_JSON_PROMPT}\n{text}"
        try:
            DEBAG = True
            if not DEBAG:
                refiner_result = await self.ollama_client.generate(
                    model=settings.LLM_MODEL_REFINER,
                    prompt=prompt,
                    format="json",
                    stream=False,
                    options={"temperature": 0.4, "num_ctx": 24000},
                )
                content_str = refiner_result.response

            else:
                refiner_result = await self.openai_client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                )
                content_str = refiner_result.choices[0].message.content

        except (openai.APIConnectionError, openai.RateLimitError, httpx.HTTPError) as e:
            raise RefinerConnectionError("Ошибки при подключении к АПИ AI") from e

        except (ollama.RequestError, ollama.ResponseError) as e:
            raise RefinerOllamaError("Ошибки при работе с Ollama") from e

        except openai.APIStatusError as e:
            raise RefinerConnectionError(
                f"LLM API вернул {e.status_code}: {e.message}"
            ) from e

        try:
            structured_dict = json.loads(content_str)
        except json.JSONDecodeError as e:
            raise RefinerBadResponseError("LLM вернула невалидный json") from e

        # raw_json_string = refiner_result.get("response", "")
        # structured_dict = json.loads(raw_json_string)

        return structured_dict
