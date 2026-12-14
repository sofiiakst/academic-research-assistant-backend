from pydantic import BaseModel
from typing import Optional

class ReportRequest(BaseModel):
    chat_id: str
    pdf_urls: list[str]

class ReportResponse(BaseModel):
    report: str
    chat_id: str

class MessageItem(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    chat_id: str
    messages: list[MessageItem]        # conversation history
    new_message: str                   # latest user question
    pdf_urls: Optional[list[str]] = [] # extra PDFs attached mid-chat

class ChatResponse(BaseModel):
    chat_id: str
    content: str

class MethodsRequest(BaseModel):
    chat_id: str
    pdf_urls: list[str]

class MethodsResponse(BaseModel):   # only if you ever add a non-streaming variant
    guide: str
    chat_id: str