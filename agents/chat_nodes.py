import json
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from agents.state import ChatState
from config import settings

llm = ChatOpenAI(
    model="gpt-4o-mini-2024-07-18",          # swap for "gpt-4.1-nano" if you want it even cheaper
    api_key=settings.openai_api_key,
    temperature=0.2,
    max_tokens=1024,
    streaming=True,                # this one DOES stream to the user
)

SYSTEM_MESSAGE_WITH_PDF = (
    "You are Luna, an academic research assistant. "
    "The user is viewing a specific research paper and asking questions about it. "
    "The full text of the paper is provided below. "
    "Answer questions ONLY based on what is in the paper. "
    "Always cite the specific section, page, or passage you are drawing from. "
    "If the answer is not in the paper, say so explicitly — do not speculate or use outside knowledge."
)

SYSTEM_MESSAGE_WITHOUT_PDF = (
    "You are Luna, an academic research assistant. "
    "Answer questions accurately and concisely. "
    "Be precise and academic in tone."
)


# ── Answer node ───────────────────────────────────────────────────────────────
# Mirrors the simple mode "agent" node from your TS createWorkFlow

answer_prompt = ChatPromptTemplate.from_messages([
    ("system", "{system_message}"),   # dropped Anthropic-only cache_control here too
    ("human", (
        "{pdf_context}"
        "Conversation so far:\n{history}\n\n"
        "User: {question}"
    )),
])

answer_pipe = answer_prompt | llm


async def answer_question(state: ChatState) -> ChatState:
    # Build conversation history string from message objects
    history_lines = []
    for msg in state["messages"][:-1]:  # exclude the latest human message
        if isinstance(msg, HumanMessage):
            history_lines.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            history_lines.append(f"Assistant: {msg.content}")

    history = "\n".join(history_lines) if history_lines else "No prior conversation."

    # Latest user question is the last message
    last_msg = state["messages"][-1]
    question = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
    has_pdf = bool(state.get("pdf_context", "").strip())
    # Include PDF context if present
    pdf_context = ""
    if has_pdf:
        pdf_context = (
            f"Here is the full text of the paper the user is viewing:\n\n"
            f"{state['pdf_context']}\n\n"
            f"---\n\n"
        )

    result = await answer_pipe.ainvoke({
        "system_message": SYSTEM_MESSAGE_WITH_PDF if has_pdf else SYSTEM_MESSAGE_WITHOUT_PDF,
        "pdf_context": pdf_context,
        "history": history,
        "question": question,
    })

    # Extract text safely (Claude may return list of blocks)
    content = result.content
    if isinstance(content, list):
        text = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    else:
        text = str(content)

    return {
        **state,
        "final_answer": text,
        "messages": [AIMessage(content=text)],
    }