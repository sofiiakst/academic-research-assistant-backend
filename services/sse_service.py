import json
from enum import Enum

SSE_DONE_MESSAGE = "[DONE]"
SSE_DATA_PREFIX = "data: "
SSE_LINE_DELIMITER = "\n\n"

class StreamMessageType(str, Enum):
    TOKEN = "token"
    ERROR = "error"
    CONNECTED = "connected"
    DONE = "done"
    TOOL_START = "tool_start"
    TOOL_END = "tool_end"

def format_sse(payload: dict) -> str:
    return f"{SSE_DATA_PREFIX}{json.dumps(payload)}{SSE_LINE_DELIMITER}"

def sse_token(token: str) -> str:
    return format_sse({"type": StreamMessageType.TOKEN, "token": token})

def sse_error(error: str) -> str:
    return format_sse({"type": StreamMessageType.ERROR, "error": error})

def sse_connected() -> str:
    return format_sse({"type": StreamMessageType.CONNECTED})

def sse_tool_start(tool: str, input: dict) -> str:
    return format_sse({"type": StreamMessageType.TOOL_START, "tool": tool, "input": input})

def sse_tool_end(tool: str, output: dict) -> str:
    return format_sse({"type": StreamMessageType.TOOL_END, "tool": tool, "output": output})

def sse_done() -> str:
    return f"{SSE_DATA_PREFIX}{SSE_DONE_MESSAGE}{SSE_LINE_DELIMITER}"