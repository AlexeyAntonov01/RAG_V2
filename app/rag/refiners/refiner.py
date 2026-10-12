from ollama import AsyncClient
from app.config import settings
from app.prompts.refiner_json import REFINER_JSON_PROMPT
import json


class Refiner:


    def __init__(self,ollama_client: AsyncClient):

       self.ollama_client = ollama_client
    
    async def refine(self,text:str):
        
        try:
            prompt = f"{REFINER_JSON_PROMPT}\n{text}"
            refiner_result = await self.ollama_client.generate(model=settings.LLM_MODEL_REFINER,
                                                               prompt=prompt,
                                                               format="json",
                                                               stream=False,
                                                               options={"temperature": 0.2,"num_ctx": 24000}
                                                               )

            raw_json_string = refiner_result.get('response', '')
            structured_dict = json.loads(raw_json_string)

            return structured_dict
        
        except Exception as e:
            
            return {
                "title": f"Ошибка: {str(e)}",
                "date": "ERROR",
                "summary": "Нейросеть упала с ошибкой."
            }



