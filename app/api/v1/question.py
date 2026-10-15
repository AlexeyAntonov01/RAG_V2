from fastapi import APIRouter,Depends
from app.dependencies import get_rag


question_router = APIRouter(prefix="/question")

@question_router.post("/ask")
async def create_document(question:str,rag = Depends(get_rag)):
    
    try:
        
      result = await rag.ask(question)
      return {"result": result}

    except Exception as e:
        raise e
    


    

