from fastapi import APIRouter, HTTPException
from models.schemas import ReportRequest, ReportResponse, ChatRequest
from services.report_service import generate_report_stream 
from fastapi.responses import StreamingResponse
from services.chat_service import chat_stream


router = APIRouter()

@router.post("/generate-report", response_model=ReportResponse)
async def generate_report_endpoint(body: ReportRequest):
    return StreamingResponse(
        generate_report_stream(body.chat_id, body.pdf_urls),
        media_type="text/event-stream",
    )

@router.post("/chat")
async def chat_endpoint(body: ChatRequest):
    return StreamingResponse(
        chat_stream(
            chat_id=body.chat_id,
            messages=[m.model_dump() for m in body.messages],
            new_message=body.new_message,
            pdf_urls=body.pdf_urls or [],
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )