from typing import Annotated

from fastapi import APIRouter, Depends

from app.dependencies import get_rag
from app.rag.rag_manager import RagManager
from app.rag.schemas import QuestionRequest

question_router = APIRouter(prefix="/api/v1/question")


@question_router.post("")
async def ask_question(
    body: QuestionRequest, rag: Annotated[RagManager, Depends(get_rag)]
):

    response_result = await rag.ask(body.question)
    return {"result": response_result}


@question_router.post("/agent")
async def ask_question_agent(
    body: QuestionRequest, rag: Annotated[RagManager, Depends(get_rag)]
):

    response_result = await rag.ask_agent(body.question)
    return {"result": response_result}
