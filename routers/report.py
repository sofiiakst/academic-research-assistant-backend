from fastapi import APIRouter, HTTPException
from models.schemas import ReportRequest, ReportResponse, ChatRequest,  MethodsRequest
from services.report_service import generate_report_stream 
from fastapi.responses import StreamingResponse
from services.chat_service import chat_stream
from services.method_service import generate_methods_stream

from fastapi import Depends
from services.auth import require_user_id


router = APIRouter()

SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

@router.post("/generate-report", response_model=ReportResponse)
async def generate_report_endpoint(body: ReportRequest, user_id: str = Depends(require_user_id)):
    return StreamingResponse(
        generate_report_stream(body.chat_id, body.pdf_urls, user_id),
        media_type="text/event-stream",
         headers=SSE_HEADERS,
    )

@router.post("/chat")
async def chat_endpoint(body: ChatRequest, user_id: str = Depends(require_user_id)):
    return StreamingResponse(
        chat_stream(
            chat_id=body.chat_id,
            messages=[m.model_dump() for m in body.messages],
            new_message=body.new_message,
            user_id=user_id,
            pdf_urls=body.pdf_urls or [],
        ),
        media_type="text/event-stream",
         headers=SSE_HEADERS,
    )
@router.post("/methods")                            
async def methods_endpoint(body: MethodsRequest, user_id: str = Depends(require_user_id)):
    return StreamingResponse(
        generate_methods_stream(body.chat_id, body.pdf_urls , user_id),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )