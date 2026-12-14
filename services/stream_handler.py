from typing import Any, AsyncGenerator
from services.sse_service import (
    sse_token, sse_tool_start, sse_tool_end,
    sse_error, sse_done, sse_connected
)
from services.convex_client import convex_mutation
from services.usage_service import usage_guard, plan_report, plan_chat, QuotaExceeded


async def stream_graph_events(
    graph: Any,
    initial_state: dict,
    chat_id: str,
    user_id: str,
) -> AsyncGenerator[str, None]:

    yield sse_connected()

    final_report = ""
    has_streamed_content = False

    try:
        # Everything that can reach a model runs inside the guard.
        async with usage_guard(user_id, "report", plan_report(initial_state["pdf_texts"])):
            async for event in graph.astream_events(initial_state, version="v2"):
                kind = event["event"]
                name = event.get("name", "")
                tags = event.get("tags", [])

                # ── on_chain_start ────────────────────────────────────────────────
                if kind == "on_chain_start":
                    if name in ("compare_viewpoints", "find_external_sources", "assemble_report"):
                        yield sse_tool_start(name, {})

                # ── on_chain_end ──────────────────────────────────────────────────
                elif kind == "on_chain_end":
                    if name in ("extract_claims", "compare_viewpoints", "find_external_sources"):
                        yield sse_tool_end(name, {})

                    # Mirror of the Next.js on_chain_end / LangGraph fallback block
                    # If no tokens streamed yet and the graph finished, grab output
                    elif name == "LangGraph" and not has_streamed_content:
                        output = event.get("data", {}).get("output", {})
                        if isinstance(output, dict):
                            fallback = output.get("final_report", "")
                            if fallback.strip():
                                yield sse_token(fallback)
                                final_report = fallback
                                has_streamed_content = True

                    elif name == "assemble_report":
                        output = event.get("data", {}).get("output", {})
                        if isinstance(output, dict):
                            final_report = output.get("final_report", final_report)

                # ── on_chat_model_stream ──────────────────────────────────────────
                elif kind == "on_chat_model_stream":
                    # Only stream tokens from assemble_report, not intermediate nodes
                    if "assemble_report" in tags:
                        chunk = event.get("data", {}).get("chunk")
                        if chunk:
                            # Claude returns content as list of blocks
                            content = chunk.content
                            text = ""
                            if isinstance(content, str):
                                text = content
                            elif isinstance(content, list):
                                text = "".join(
                                    block.get("text", "") if isinstance(block, dict) else ""
                                    for block in content
                                )
                            if text.strip():
                                final_report += text
                                has_streamed_content = True
                                yield sse_token(text)

                # ── on_tool_start / on_tool_end ───────────────────────────────────
                elif kind == "on_tool_start":
                    yield sse_tool_start(name or "unknown", event.get("data", {}).get("input", {}))

                elif kind == "on_tool_end":
                    yield sse_tool_end(name or "unknown", event.get("data", {}).get("output", {}))

        # Store once, from Python, after stream is complete (not a model call: outside the guard)
        if final_report.strip():
            await convex_mutation("messages:store", {
                "chatId": chat_id,
                "content": final_report,
                "role": "assistant",
            })

        yield sse_done()

    except QuotaExceeded as e:
        yield sse_error(e.user_message)
        yield sse_done()
    except Exception as e:
        yield sse_error(str(e))
        yield sse_done()


async def stream_chat_events(
    graph: Any,
    initial_state: dict,
    chat_id: str,
    user_id: str,
    pdf_url: str = "",
) -> AsyncGenerator[str, None]:

    yield sse_connected()
    final_answer = ""
    has_streamed_content = False

    # Size of what will be sent to the model: the paper text plus the conversation
    prompt_chars = len(initial_state.get("pdf_context", "")) + sum(
        len(str(m.content)) for m in initial_state.get("messages", [])
    )

    try:
        async with usage_guard(user_id, "chat", plan_chat(prompt_chars, max_out_tokens=1024)):
            async for event in graph.astream_events(initial_state, version="v2"):
                kind = event["event"]
                name = event.get("name", "")

                # Stream tokens from the answer_question node only
                if kind == "on_chat_model_stream":
                    chunk = event.get("data", {}).get("chunk")
                    if chunk:
                        content = chunk.content
                        text = ""
                        if isinstance(content, str):
                            text = content
                        elif isinstance(content, list):
                            text = "".join(
                                block.get("text", "") if isinstance(block, dict) else ""
                                for block in content
                            )
                        if text:
                            final_answer += text
                            has_streamed_content = True
                            yield sse_token(text)

                # Fallback: grab final_answer from state if no tokens streamed
                elif kind == "on_chain_end" and name == "LangGraph":
                    if not has_streamed_content:
                        output = event.get("data", {}).get("output", {})
                        if isinstance(output, dict):
                            fallback = output.get("final_answer", "")
                            if fallback.strip():
                                yield sse_token(fallback)
                                final_answer = fallback
                                has_streamed_content = True

        # Store the answer: Python owns persistence for both report and chat
        if final_answer.strip():
            mutation_args = {
                "chatId": chat_id,
                "content": final_answer,
                "role": "assistant",
            }
            if pdf_url:
                mutation_args["pdfUrl"] = pdf_url
            await convex_mutation("messages:store", mutation_args)

        yield sse_done()

    except QuotaExceeded as e:
        yield sse_error(e.user_message)
        yield sse_done()
    except Exception as e:
        yield sse_error(str(e))
        yield sse_done()