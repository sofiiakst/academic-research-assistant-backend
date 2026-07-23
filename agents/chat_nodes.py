import json
import traceback
from typing import Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from agents.state import ChatState
from config import settings

# Reuse the exact same tools the report pipeline uses — same arXiv/PubMed
# behavior, same defensive query-length capping, same timeout handling.
from agents.nodes import arxiv_search, pubmed_search


def extract_text_content(result) -> str:
    """Safely extract text from an LLM response regardless of provider/content format."""
    content = result.content
    if isinstance(content, str):
        return content.strip()
    elif isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return ""


llm = ChatOpenAI(
    model="gpt-4o-mini-2024-07-18",
    api_key=settings.openai_api_key,
    temperature=0.2,
    max_tokens=1024,
    streaming=True,
)


class SearchDecision(BaseModel):
    needs_search: bool = Field(
        ..., description=(
            "True ONLY if the user is explicitly asking for external/outside "
            "papers, further reading, related work, or sources beyond the "
            "current PDF. False for any question answerable from the paper "
            "itself, even if it's a broad or conceptual question."
        )
    )
    queries: list[str] = Field(
        default_factory=list,
        max_length=4,
        description=(
            "If needs_search is True: 1-4 SHORT keyword search queries (3-6 "
            "words each) capturing the core concept the user wants more "
            "sources on. Never full titles, never author names, never years. "
            "Empty list if needs_search is False."
        ),
    )

classifier_llm = ChatOpenAI(
    model="gpt-4o-mini-2024-07-18",
    api_key=settings.openai_api_key,
    temperature=0,
    max_tokens=256,
    streaming=False,
).with_structured_output(SearchDecision)

classifier_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Decide whether the user's latest message is asking for EXTERNAL sources "
     "(other papers, further reading, related research) beyond the PDF they're "
     "already viewing. Most questions about paper content are NOT this — only "
     "classify needs_search=True for explicit requests like 'find more papers "
     "on this', 'what other research exists on X', 'any related work?', "
     "'sources for further reading'."),
    ("human", "User's question: {question}\n\nConversation context:\n{history}"),
])

classifier_pipe = classifier_prompt | classifier_llm


async def maybe_search_external(question: str, history: str) -> str:
    """Returns a formatted markdown list of real search results, or '' if no
    search was needed or nothing was found. Never fabricated."""
    try:
        decision = await classifier_pipe.ainvoke({"question": question, "history": history})
    except Exception as e:
        print(f"[chat] search classification failed: {e!r}", flush=True)
        traceback.print_exc()
        return ""

    if not decision.needs_search or not decision.queries:
        return ""

    print(f"[chat] search queries: {decision.queries}", flush=True)
    results = []
    for q in decision.queries[:4]:
        for search_fn in (arxiv_search, pubmed_search):
            try:
                out = await search_fn.ainvoke({"query": q})
                print(f"[chat]   {search_fn.name}('{q}') → {len(out)} results", flush=True)
                results.extend(out)
            except Exception as e:
                print(f"[chat] {search_fn.name} failed: {e!r}", flush=True)
                continue

    if not results:
        return ""

    return "\n".join(
        f"[{i+1}] **[{r['title']}]({r['link']})**  \n📚 {r['source']}"
        for i, r in enumerate(results[:5])
    )


# ── Step 2: answer, with real sources if any were found ─────────────────────

SYSTEM_MESSAGE_WITH_PDF = (
    "You are Luna, an academic research assistant. "
    "The user is viewing a specific research paper and asking questions about it. "
    "The full text of the paper is provided below. "
    "Answer questions ONLY based on what is in the paper. "
    "Always cite the specific section, page, or passage you are drawing from. "
    "If the answer is not in the paper, say so explicitly — do not speculate or use outside knowledge.\n\n"
    "EXTERNAL SOURCES RULE: You have NO knowledge of external papers beyond what "
    "appears in the 'External sources found' section below, if present. If that "
    "section is empty or absent, and the user asks for outside papers/further "
    "reading, tell them plainly that no external sources were found for this — "
    "do NOT name, cite, or reference any paper from memory. If external sources "
    "ARE provided below, you may mention them, and every single one you mention "
    "MUST use its exact markdown link [Title](URL) from that data — never alter "
    "the URL, never invent an additional one."
)

SYSTEM_MESSAGE_WITHOUT_PDF = (
    "You are Luna, an academic research assistant. "
    "Answer questions accurately and concisely. "
    "Be precise and academic in tone.\n\n"
    "EXTERNAL SOURCES RULE: You have NO knowledge of external papers beyond what "
    "appears in the 'External sources found' section below, if present. If that "
    "section is empty or absent, and the user asks for outside papers/further "
    "reading, tell them plainly that no external sources were found — do NOT "
    "name, cite, or reference any paper from memory."
    "MUST use its exact markdown link [Title](URL) from that data — never alter "
    "the URL, never invent an additional one."
)

answer_prompt = ChatPromptTemplate.from_messages([
    ("system", "{system_message}"),
    ("human", (
        "{pdf_context}"
        "{external_context}"
        "Conversation so far:\n{history}\n\n"
        "User: {question}"
    )),
])

answer_pipe = answer_prompt | llm


async def answer_question(state: ChatState) -> ChatState:
    history_lines = []
    for msg in state["messages"][:-1]:
        if isinstance(msg, HumanMessage):
            history_lines.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            history_lines.append(f"Assistant: {msg.content}")
    history = "\n".join(history_lines) if history_lines else "No prior conversation."

    last_msg = state["messages"][-1]
    question = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
    has_pdf = bool(state.get("pdf_context", "").strip())

    pdf_context = ""
    if has_pdf:
        pdf_context = (
            f"Here is the full text of the paper the user is viewing:\n\n"
            f"{state['pdf_context']}\n\n---\n\n"
        )

    # Only searches when the classifier determines the user actually wants
    # external sources — most turns skip this entirely, no added latency.
    external_results = await maybe_search_external(question, history)
    external_context = (
        f"External sources found (use ONLY these if citing outside papers):\n{external_results}\n\n---\n\n"
        if external_results
        else "External sources found: none.\n\n---\n\n"
    )

    result = await answer_pipe.ainvoke({
        "system_message": SYSTEM_MESSAGE_WITH_PDF if has_pdf else SYSTEM_MESSAGE_WITHOUT_PDF,
        "pdf_context": pdf_context,
        "external_context": external_context,
        "history": history,
        "question": question,
    })

    text = extract_text_content(result)

    return {
        **state,
        "final_answer": text,
        "messages": [AIMessage(content=text)],
    }