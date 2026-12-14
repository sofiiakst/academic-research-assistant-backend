from services.pdf_service import extract_all_pdfs
from services.sse_service import sse_token
from services.stream_handler import stream_graph_events
from agents.langgraph import build_report_graph
from typing import AsyncGenerator

async def generate_report_stream(
    chat_id: str,
    pdf_urls: list[str],
    user_id: str 
) -> AsyncGenerator[str, None]:

    # 1. Download + extract — emit a progress token before the slow I/O
    yield sse_token("📄 Downloading and extracting PDFs...\n\n")
    pdf_texts, pdf_filenames = await extract_all_pdfs(pdf_urls)

    # 2. Build graph and hand off all event processing to stream_handler
    graph = build_report_graph()

    async for chunk in stream_graph_events(
        graph=graph,
        initial_state={
            "chat_id": chat_id,
            "pdf_texts": pdf_texts,
            "pdf_filenames": pdf_filenames,
            "claims": [],
            "debates": [],
            "external_sources": "",
            "final_report": "",
        },
        chat_id=chat_id,
        user_id=user_id, 
    ):
        yield chunk