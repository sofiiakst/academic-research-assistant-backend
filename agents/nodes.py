from agents.state import ReportState, Claim, Debate, ChunkWorkerState
import json
import operator
from typing import Annotated
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from config import settings
from langchain_core.tools import tool
import httpx
import xmltodict
from langgraph.types import Send
from services.pdf_service import chunk_pdf_text
from langchain_core.messages import SystemMessage
import asyncio
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from anthropic import RateLimitError
from sentence_transformers import SentenceTransformer
import numpy as np

# Load once at module level — stays in memory, no reload per request
_embedder = SentenceTransformer("all-MiniLM-L6-v2")  



def extract_text_content(result) -> str:
    """Safely extract text from Claude response regardless of content format."""
    content = result.content
    if isinstance(content, str):
        return content.strip()
    elif isinstance(content, list):
        # Claude streaming returns list of blocks: [{"type": "text", "text": "..."}]
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return ""


llm = ChatAnthropic(
    model_name="claude-sonnet-4-5-20250929",
    api_key=settings.anthropic_api_key,
    streaming=True,
    temperature=0.5,
    max_tokens_to_sample=4096,
    default_headers={
        "anthropic-beta": "prompt-caching-2024-07-31",
    },
)

@tool
async def arxiv_search(query: str) -> list[dict]:
    """Search for academic papers on arXiv given a search query string."""

    async with httpx.AsyncClient(follow_redirects=True) as client:
        res = await client.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": f"all:{query}", "start": 0, "max_results": 5},
            timeout=15,
        )
        res.raise_for_status()

    # xmltodict turns the Atom feed into a clean dict
    feed = xmltodict.parse(res.text)
    entries = feed.get("feed", {}).get("entry", [])

    # handle single result (xmltodict won't wrap it in a list)
    if isinstance(entries, dict):
        entries = [entries]

    return [
        {
            "title": e.get("title", "").strip(),
            "link": e.get("id", "").strip(),
            "source": "arXiv",
        }
        for e in entries
    ]

@tool
async def pubmed_search(query: str) -> list[dict]:
    """Search for biomedical academic papers on PubMed given a search query string."""
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    async with httpx.AsyncClient(timeout=15) as client:
        # Step 1 — get IDs
        search_res = await client.get(
            f"{base}/esearch.fcgi",
            params={"db": "pubmed", "retmode": "json", "retmax": 5, "term": query},
        )
        search_res.raise_for_status()
        ids = search_res.json()["esearchresult"]["idlist"]

        if not ids:
            return []

        # Step 2 — get summaries
        summary_res = await client.get(
            f"{base}/esummary.fcgi",
            params={"db": "pubmed", "retmode": "json", "id": ",".join(ids)},
        )
        summary_res.raise_for_status()
        result = summary_res.json().get("result", {})

    return [
        {
            "title": result[uid].get("title", ""),
            "link": f"https://pubmed.ncbi.nlm.nih.gov/{uid}/",
            "source": "PubMed",
        }
        for uid in ids
        if uid in result
    ]


# ── Bind tools to a dedicated LLM instance for this agent only ────────────────

tools = [arxiv_search, pubmed_search]
tools_by_name = {t.name: t for t in tools}



# ── Extract Claims ─────────────────────────────────────────────────────────────

extract_claims_prompt = ChatPromptTemplate.from_messages([
    SystemMessage(
        content=(
            "You are extracting claims from a section of an academic paper.\n\n"
            "Paper filename: {filename}\n"
            "Section: chunk {chunk_index} of {total_chunks}\n\n"
            "Text:\n{text}\n\n"
            "Return ONLY a valid JSON array. Each object must have:\n"
            "Extract a MAXIMUM of 2 claims per chunk. Prioritize the most significant, \n"
            "distinct argumentative or factual claims only. Skip minor details.\n"
            "- 'author': inferred from text, else use filename\n"
            "- 'paper_title': full title if mentioned, else use filename\n"
            "- 'topic': academic subject of the claim\n"
            "- 'claim_text': a specific factual or argumentative claim\n"
            "- 'page_hint': approximate location if determinable, else ''\n\n"
            "If this chunk contains no meaningful claims return [].\n"
            "No markdown. No explanation. Pure JSON only."
        ),
        additional_kwargs={"cache_control": {"type": "ephemeral"}},
    ),
    ("human", "Filename: {filename}\nChunk {chunk_index}/{total_chunks}\n\n{text}"),
])

extract_claims_pipe = extract_claims_prompt | llm


# ── Fan-out: one Send() per chunk across all PDFs ─────────────────────────────

def assign_chunk_workers(state: ReportState) -> list[Send]:
    sends = []
    for i, text in enumerate(state["pdf_texts"]):
        filename = state["pdf_filenames"][i]
        chunks = chunk_pdf_text(text, filename)
        for chunk in chunks:
            sends.append(Send("chunk_worker", {"chunk": chunk, "claims": []}))
    return sends


# ── Worker: one LLM call per chunk, all fire in parallel ─────────────────────
_api_semaphore = asyncio.Semaphore(3)
@retry(
    retry=retry_if_exception_type(RateLimitError),
    wait=wait_exponential(multiplier=1, min=4, max=30),
    stop=stop_after_attempt(4),
)
async def _invoke_with_retry(pipe, args: dict):
    async with _api_semaphore:
        return await pipe.ainvoke(args)
async def chunk_worker(state: ChunkWorkerState) -> dict:
    chunk = state["chunk"]

    result = await _invoke_with_retry(extract_claims_pipe, {
        "filename": chunk["filename"],
        "chunk_index": chunk["chunk_index"] + 1,
        "total_chunks": chunk["total_chunks"],
        "text": chunk["text"],
    })
    text = extract_text_content(result)
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        parsed = json.loads(text) if text else []
    except json.JSONDecodeError:
        parsed = []

    claims = [
        Claim(
            paper_title=item.get("paper_title", chunk["filename"]),
            pdf_filename=chunk["filename"],
            author=item.get("author", chunk["filename"]),
            topic=item.get("topic", "general"),
            claim_text=item["claim_text"],
            page_hint=item.get("page_hint", ""),
        )
        for item in parsed
        if "claim_text" in item   # guard against malformed LLM output
    ][:2]

    # operator.add in ChunkWorkerState merges this list into parent state
    return {"claims": claims}

# ── Deduplicate Claims ─────────────────────────────────────────────────────────
SIMILARITY_THRESHOLD = 0.85
EMBEDDING_BATCH_SIZE = 32  # tune this based on your RAM

def _encode_in_batches(texts: list[str], batch_size: int) -> np.ndarray:
    """Encode texts in chunks to avoid holding all embeddings in memory at once."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        batch_embeddings = _embedder.encode(batch, convert_to_numpy=True)
        all_embeddings.append(batch_embeddings)
    return np.vstack(all_embeddings)

async def deduplicate_claims(state: ReportState) -> ReportState:
    claims = state["claims"]
    if not claims:
        return state

    # Only deduplicate WITHIN the same paper
    # Cross-paper similar claims are intentional — they form debate clusters
    claims_by_paper: dict[str, list[Claim]] = {}
    for claim in claims:
        claims_by_paper.setdefault(claim["paper_title"], []).append(claim)

    deduplicated: list[Claim] = []

    for paper_title, paper_claims in claims_by_paper.items():
        if len(paper_claims) <= 3:
            deduplicated.extend(paper_claims)
            continue

        texts = [c["claim_text"] for c in paper_claims]
        embeddings = _encode_in_batches(texts, EMBEDDING_BATCH_SIZE)


        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-10)

        kept_indices = []
        kept_embeddings = []

        for i, emb in enumerate(embeddings):
            if not kept_embeddings:
                kept_indices.append(i)
                kept_embeddings.append(emb)
                continue

            similarities = np.dot(kept_embeddings, emb)
            if similarities.max() < SIMILARITY_THRESHOLD:
                kept_indices.append(i)
                kept_embeddings.append(emb)

        deduplicated.extend([paper_claims[i] for i in kept_indices])

    return {**state, "claims": deduplicated}


# ── Compare Viewpoints ─────────────────────────────────────────────────────────

compare_viewpoints_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an academic research assistant identifying intellectual debates between papers.\n\n"
        "Here are the attributed claims from each paper:\n{claims_json}\n\n"
        "Return ONLY a valid JSON array of debate objects. Each must have:\n"
        "- 'topic': the subject of disagreement between papers\n"
        "- 'positions': array of objects with 'paper_title', 'author', 'argument'\n\n"
        "Only include genuine disagreements or contrasting positions. No markdown. Pure JSON."
    ),
    (
        "human",
        "Here are the attributed claims from each paper:\n{claims_json}\n\nIdentify the debates."
    ),
])

compare_viewpoints_pipe = compare_viewpoints_prompt | llm


async def compare_viewpoints(state: ReportState) -> ReportState:
    claims_by_paper = {}
    for claim in state["claims"]:
        key = claim["paper_title"]
        claims_by_paper.setdefault(key, []).append(claim)
    slim_for_compare = {
        paper: [
            {
                "author": c["author"],
                "claim_text": c["claim_text"],
            }
            for c in claims[:8]
        ]
        for paper, claims in claims_by_paper.items()
    }
    result = await compare_viewpoints_pipe.ainvoke({
        "claims_json": json.dumps(slim_for_compare, indent=2)
    })

    text = extract_text_content(result)

    if not text:
        # No debates found — return empty list rather than crashing
        return {**state, "debates": []}

    # Strip markdown fences if the LLM adds them despite instructions
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        debates = json.loads(text)
    except json.JSONDecodeError as e:
        print(f"compare_viewpoints JSON parse failed: {e}\nRaw content: {text[:500]}")
        debates = []

    return {**state, "debates": debates}


# ── External Sources ───────────────────────────────────────────────────────────
external_sources_llm = llm.bind_tools(tools)
external_sources_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a research assistant that retrieves academic papers.\n\n"
        "You MUST use the available tools to find academic papers.\n\n"
        "Based on these debate topics and claims:\n{debates_json}\n\n"
        "Your task is to find relevant academic papers ONLY from the provided tools "
        "(e.g., arXiv, PubMed).\n\n"
        "Return a list of results in the following format:\n"
        "- Title: <paper title>\n"
        "  Link: <direct URL>\n"
        "  Source: <arXiv or PubMed>\n\n"
        "Rules:\n"
        "- DO NOT summarize\n"
        "- DO NOT explain\n"
        "- DO NOT include anything except the list\n"
        "- Only include real results returned by tools\n"
        "- Prefer recent and highly relevant papers\n"
        "- Maximum 10 results\n"
    ),
    (
        "human",
        "Find academic papers relevant to these debate topics and claims:\n{debates_json}"
    ),
])

external_sources_pipe = external_sources_prompt | external_sources_llm


async def find_external_sources(state: ReportState) -> ReportState:
    result = await external_sources_pipe.ainvoke({
        "debates_json": json.dumps(state["debates"], indent=2)
    })

    # result may be a tool_call message rather than plain text if the LLM
    # decides to call a tool. We need to handle both cases.
    if result.tool_calls:
        # Execute the tool calls and collect all results
        tool_results = []
        for tool_call in result.tool_calls:
            tool = tools_by_name.get(tool_call["name"]) 
            if not tool:
                 print(f"Tool not found: {tool_call['name']}")
                 continue
            try:
                output = await tool.ainvoke(tool_call["args"])
                tool_results.extend(output)
            except Exception as e:
                print(f"Tool execution error ({tool_call['name']}): {e}")
                continue

        # Format into the plain list the assemble_report agent expects
        formatted = "\n".join(
    f"[{i+1}] **[{r['title']}]({r['link']})**  \n"
    f"📚 {r['source']}"
    for i, r in enumerate(tool_results)
)
    else:
        # LLM returned prose directly (shouldn't happen often given the prompt)
        formatted = result.content

    return {**state, "external_sources": formatted}


# ── Assemble Report ────────────────────────────────────────────────────────────
assemble_report_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are writing a structured academic research report.\n\n"

        "Your TOP priority is clarity, readability, and professional presentation.\n\n"

        "FORMATTING RULES (VERY IMPORTANT):\n"
        "- Use Markdown headings (## for main sections, ### for subsections)\n"
        "- Use bullet points for lists instead of long paragraphs\n"
        "- Keep paragraphs short (2–4 lines max)\n"
        "- Highlight key concepts and main section titles such as overview, key claims, debates etc , using **bold**\n"
        "- Use clean spacing between sections\n"
        "- Avoid dense walls of text\n"
        "- Use emojis sparingly to improve readability (e.g., 🧠 📊 ⚠️)\n\n"

        "CITATION RULES:\n"
        "- Always cite paper title, pdf filename, and authors inline\n"
        "- Replace raw PDF IDs with readable names (e.g., PDF 1, PDF 2)\n"
        "- Maintain consistent citation format throughout\n\n"

        "CONTENT INPUTS:\n"
        "Attributed claims per paper:\n{claims_json}\n\n"
        "Identified debates:\n{debates_json}\n\n"
        "External context:\n{external_sources}\n\n"

        "STRUCTURE YOUR REPORT EXACTLY AS FOLLOWS:\n\n"

        "## 📘 Overview\n"
        "- Brief summary of the topic and key contributions\n\n"

        "## 🧠 Key Claims\n"
        "- Group claims by paper briefly\n"
        "- Use bullet points for clarity\n"
        "- Highlight important findings\n\n"

        "## ⚖️ Debates\n"
        "- Present debates using this format:\n"
        "'[Author A] ([Paper Title A]) argues X, while [Author B] ([Paper Title B]) contends Y.'\n"
        "- Clearly explain the disagreement and implications\n\n"

        "## 🌍 External Context\n"
        "- Integrate external sources naturally\n"
        

        "## ✅ Conclusion\n"
        "- Summarize key insights\n"
        "- Highlight implications and future directions\n\n"

        "FINAL INSTRUCTIONS:\n"
        "- Ensure the report is visually clean and easy to scan\n"
        "- Ensure the final sentence is complete (no truncation)\n"
        "- Do NOT include internal IDs, JSON, or raw data structures in the output\n"
        "- Focus on producing a polished, publication-quality report\n"
    ),
    (
        "human",
        "Attributed claims per paper:\n{claims_json}\n\n"
        "Identified debates:\n{debates_json}\n\n"
        "External context:\n{external_sources}\n\n"
        "Write the report following all formatting and structure rules."
    ),
])

assemble_report_pipe = assemble_report_prompt | llm


async def assemble_report(state: ReportState) -> ReportState:
    result = await assemble_report_pipe.ainvoke({
        "claims_json": json.dumps(state["claims"], indent=2),
        "debates_json": json.dumps(state["debates"], indent=2),
        "external_sources": state["external_sources"],
    })

    return {**state, "final_report": result.content}