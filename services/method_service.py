from typing import AsyncGenerator

from services.pdf_service import extract_all_pdfs
from services.sse_service import sse_token
from services.meth_stream_handler import stream_methods_events
from agents.methods_graph import build_methods_graph


async def generate_methods_stream(
    chat_id: str,
    pdf_urls: list[str],
    user_id: str 

) -> AsyncGenerator[str, None]:

    yield sse_token("📄 Downloading and extracting PDFs...\n\n")
    pdf_texts, pdf_filenames = await extract_all_pdfs(pdf_urls)

    yield sse_token("🔬 Reading the methods sections...\n\n")
    graph = build_methods_graph()

    async for chunk in stream_methods_events(
        graph=graph,
        initial_state={
            "chat_id": chat_id,
            "pdf_texts": pdf_texts,
            "pdf_filenames": pdf_filenames,
            "metadata_by_filename": {},
            "method_profiles": [],
            "comparison": {},
            "final_guide": "",
            "equation_explanations": [],
            "guide_ok": False,
            "analysis_failures": [],
            


        },
        chat_id=chat_id,
        user_id=user_id
    ):
        yield chunk