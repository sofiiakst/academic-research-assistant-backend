from typing import AsyncGenerator
from langchain_core.messages import HumanMessage, AIMessage
from services.pdf_service import extract_all_pdfs
from services.sse_service import sse_token
from services.stream_handler import stream_chat_events
from agents.chat_graph import build_chat_graph
from services.convex_client import convex_mutation
import asyncio

_pdf_text_cache: dict[str, str] = {}

async def _get_pdf_text(url: str) -> str:
    if url not in _pdf_text_cache:
        texts, _ = await extract_all_pdfs([url])
        _pdf_text_cache[url] = texts[0] if texts else ""
    return _pdf_text_cache[url]

async def chat_stream(
    chat_id: str,
    messages: list[dict],
    new_message: str,
    user_id: str,
    pdf_urls: list[str] | None = None,
) -> AsyncGenerator[str, None]:
    pdf_urls = pdf_urls or []
    pdf_url = pdf_urls[0] if pdf_urls else ""

    # Store the user message in Convex immediately
    user_args = {
        "chatId": chat_id,
        "content": new_message,
    }
    if pdf_url:
        user_args["pdfUrl"] = pdf_url
    await convex_mutation("messages:send", user_args)

    # Convert history to LangChain message objects
    lc_messages = []
    for msg in messages:
        if msg["role"] == "user":
            lc_messages.append(HumanMessage(content=msg["content"]))
        else:
            lc_messages.append(AIMessage(content=msg["content"]))

    # Append the new user message
    lc_messages.append(HumanMessage(content=new_message))

    # Handle any attached PDFs
    pdf_context = ""
    if pdf_urls:
        uncached = [u for u in pdf_urls if u not in _pdf_text_cache]
        if uncached:
            yield sse_token("📄 Reading PDF...\n\n")

        texts = await asyncio.gather(*[_get_pdf_text(u) for u in pdf_urls])
        pdf_context = "\n\n---\n\n".join(texts)

    graph = build_chat_graph()

    async for chunk in stream_chat_events(
        graph=graph,
        initial_state={
            "chat_id": chat_id,
            "messages": lc_messages,
            "pdf_context": pdf_context,
            "final_answer": "",
        },
        chat_id=chat_id,
        user_id=user_id,
        pdf_url=pdf_url,
    ):
        yield chunk