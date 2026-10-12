from fastapi import FastAPI,Request
from app.lifespan import lifespan
import uvicorn 
from app.api.v1.documents import router


app = FastAPI(lifespan=lifespan)
app.include_router(router)


@app.get("/")
async def main_page(request: Request):

	return {"status": "ok", "code": 200}
  