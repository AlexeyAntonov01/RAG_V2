from fastapi import APIRouter,Depends,UploadFile
from app.dependencies import get_rag


router = APIRouter(prefix="/documents", tags=["Documents"])

@router.post("")
async def create_document(file: UploadFile,rag = Depends(get_rag)):
    
    try:
        
      result = await rag.upload_file(file)
      return {"result": result}

    except Exception as e:
        raise e
