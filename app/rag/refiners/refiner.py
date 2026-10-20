import json

import httpx
from ollama import AsyncClient

from app.core.config import settings
from app.prompts.refiner_json import REFINER_JSON_PROMPT


class Refiner:
    def __init__(self, ollama_client: AsyncClient):

        self.ollama_client = ollama_client

    async def refine(self, text: str):

        prompt = f"{REFINER_JSON_PROMPT}\n{text}"
        try:
            refiner_result = await self.ollama_client.generate(
                model=settings.LLM_MODEL_REFINER,
                prompt=prompt,
                format="json",
                stream=False,
                options={"temperature": 0.4, "num_ctx": 24000},
            )

            print(refiner_result, flush=True)

        except httpx.HTTPError as e:
            raise RuntimeError(
                f"Ошибка сети при запросе к LLM Refiner Ollama: {e}"
            ) from e

        raw_json_string = refiner_result.get("response", "")
        structured_dict = json.loads(raw_json_string)

        return structured_dict
