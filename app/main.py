from fastapi import FastAPI,Request
from app.lifespan import lifespan
import uvicorn 
from app.api.v1.documents import documents_router
from app.api.v1.question import question_router


app = FastAPI(lifespan=lifespan)
app.include_router(documents_router)
app.include_router(question_router)


@app.get("/")
async def main_page(request: Request):

	return {"status": "ok", "code": 200}
  