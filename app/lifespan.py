from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.rag.rag_manager import RagManager

@asynccontextmanager
async def lifespan(app: FastAPI):


    try:
        rag = RagManager()
        app.state.rag = rag
       
    except Exception as e:
       
        raise e

    yield
   