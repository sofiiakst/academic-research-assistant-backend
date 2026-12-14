from typing import Any, AsyncGenerator
from services.sse_service import (
    sse_token, sse_tool_start, sse_tool_end,
    sse_error, sse_done, sse_connected
)
from services.convex_client import convex_mutation
from services.usage_service import usage_guard, plan_methods, QuotaExceeded


METHODS_HEADING = "# 🔬 Methods Guide"        # must match the frontend page constant
METHODS_PROGRESS_NODES = (
    "extract_metadata", "gather_data_links", "analyze_methods",
    "explain_equations", "compare_methods",
)
METHODS_GUIDE_NODE = "assemble_methods_guide"


async def stream_methods_events(
    graph: Any, initial_state: dict, chat_id: str, user_id: str,
) -> AsyncGenerator[str, None]:
    yield sse_connected()

    final_guide = ""
    guide_ok = False

    try:
        async with usage_guard(user_id, "methods", plan_methods(initial_state["pdf_texts"])):
            async for event in graph.astream_events(initial_state, version="v2"):
                kind = event["event"]
                name = event.get("name", "")

                if kind == "on_chain_start":
                    if name in METHODS_PROGRESS_NODES or name == METHODS_GUIDE_NODE:
                        yield sse_tool_start(name, {})

                elif kind == "on_chain_end":
                    if name in METHODS_PROGRESS_NODES:
                        yield sse_tool_end(name, {})
                    elif name == "LangGraph":
                        output = event.get("data", {}).get("output", {})
                        if isinstance(output, dict):
                            final_guide = output.get("final_guide", "") or ""
                            guide_ok = bool(output.get("guide_ok"))

        if final_guide.strip():
            if guide_ok:
                content = f"{METHODS_HEADING}\n\n{final_guide}"
                yield sse_token(content)
                await convex_mutation("messages:store", {
                    "chatId": chat_id,
                    "content": content,
                    "role": "assistant",
                })
            else:
                yield sse_token(final_guide)     # shown to the user, never saved as a guide

        yield sse_done()

    except QuotaExceeded as e:
        yield sse_error(e.user_message)
        yield sse_done()
    except Exception as e:
        yield sse_error(str(e))
        yield sse_done()