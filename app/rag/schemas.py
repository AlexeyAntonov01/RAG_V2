from datetime import datetime

from pydantic import BaseModel


class IngestResult(BaseModel):
    title: str
    date: str
    summary: str
    chunks_text: list[str]
    filename: str
    createdatetime: datetime


class DocuType(BaseModel):
    type: str


class QuestionRequest(BaseModel):
    question: str
