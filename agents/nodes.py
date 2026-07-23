from agents.state import ReportState, Claim, Debate, ChunkWorkerState
import json
import operator
import traceback
from typing import Annotated
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI  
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
from openai import RateLimitError as OpenAIRateLimitError   

import numpy as np
from services.pdf_service import extract_paper_metadata, chunk_pdf_text
from pydantic import BaseModel, Field
from openai import AsyncOpenAI

_openai_client = AsyncOpenAI(api_key=settings.openai_api_key)
EMBEDDING_MODEL = "text-embedding-3-small"


class SearchQueries(BaseModel):
    queries: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description=(
            "2-6 short search queries, each 3-6 keywords maximum. "
            "Use core CONCEPTS and TERMINOLOGY only — never full paper titles, "
            "never author names, never years, never the word 'arXiv' or 'PubMed'. "
            "Good: 'contrastive learning InfoNCE loss'. "
            "Bad: 'Contrastive Learning of Preferences with a Contextual InfoNCE "
            "Loss 2023 Bertram Furnkranz Muller arXiv'."
        ),
    )

def extract_text_content(result) -> str:
    """Safely extract text from response regardless of content format."""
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


llm = ChatOpenAI(
    model="gpt-5-mini-2025-08-07",
    api_key=settings.openai_api_key,
    reasoning_effort="minimal",          
    model_kwargs={"text": {"verbosity": "high"}},
    max_completion_tokens=4096,
    streaming=True,                      
)


chunk_llm = ChatOpenAI(
    model="gpt-5-mini-2025-08-07",
    api_key=settings.openai_api_key,
    reasoning_effort="low",
    max_completion_tokens=2048,
    streaming=False,   
)

compare_llm = ChatOpenAI(
    model="gpt-5-mini-2025-08-07",
    api_key=settings.openai_api_key,
    reasoning_effort="medium",
    max_completion_tokens=2048,
    streaming=False,
)

@tool
async def arxiv_search(query: str) -> list[dict]:
    """Search for academic papers on arXiv given ONE search query string.
    Call this tool multiple times (once per query) if you need to search
    for several distinct topics — do not pass multiple queries in one call."""
    if isinstance(query, list):
        query = " ".join(str(q) for q in query)
    query = str(query).strip()
    words = query.split()[:6]
    query = " ".join(words)[:300]
    if not query:
        return []

    async with httpx.AsyncClient(follow_redirects=True) as client:
        res = await client.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": f"all:{query}", "start": 0, "max_results": 5},
            timeout=15,
        )
        res.raise_for_status()

    feed = xmltodict.parse(res.text)
    entries = feed.get("feed", {}).get("entry", [])
    if isinstance(entries, dict):
        entries = [entries]

    return [
        {"title": e.get("title", "").strip(), "link": e.get("id", "").strip(), "source": "arXiv"}
        for e in entries
    ]


@tool
async def pubmed_search(query: str) -> list[dict]:
    """Search for biomedical academic papers on PubMed given ONE search query string.
    Call this tool multiple times (once per query) if you need to search
    for several distinct topics — do not pass multiple queries in one call."""
    if isinstance(query, list):
        query = " ".join(str(q) for q in query)
    query = str(query).strip()
    words = query.split()[:6]
    query = " ".join(words)[:300]
    if not query:
        return []

    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    async with httpx.AsyncClient(timeout=15) as client:
        search_res = await client.get(
            f"{base}/esearch.fcgi",
            params={"db": "pubmed", "retmode": "json", "retmax": 5, "term": query},
        )
        search_res.raise_for_status()
        ids = search_res.json()["esearchresult"]["idlist"]
        if not ids:
            return []
        summary_res = await client.get(
            f"{base}/esummary.fcgi",
            params={"db": "pubmed", "retmode": "json", "id": ",".join(ids)},
        )
        summary_res.raise_for_status()
        result = summary_res.json().get("result", {})

    return [
        {"title": result[uid].get("title", ""), "link": f"https://pubmed.ncbi.nlm.nih.gov/{uid}/", "source": "PubMed"}
        for uid in ids if uid in result
    ]


# ── Bind tools to a dedicated LLM instance for this agent only ────────────────

tools = [arxiv_search, pubmed_search]
tools_by_name = {t.name: t for t in tools}



# ── Extract Claims ─────────────────────────────────────────────────────────────

extract_claims_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are extracting claims from a section of an academic paper.\n\n"
            "Paper filename: {filename}\n"
            "Section: chunk {chunk_index} of {total_chunks}\n\n"
            "Text:\n{text}\n\n"
            "Return ONLY a valid JSON array. Each object must have:\n"
            "Extract a MAXIMUM of 2 claims per chunk. Prioritize the most significant, \n"
            "distinct argumentative or factual claims only. Skip minor details.\n"
            "- 'author': inferred from the text, else ''\n"
            "- 'paper_title': the full human-readable title of the paper if explicitly available, else ''\n"
            "- 'topic': academic subject of the claim\n"
            "- 'claim_text': a specific factual or argumentative claim\n"
            "- 'page_hint': approximate location if determinable, else ''\n\n"
            "If this chunk contains no meaningful claims return [].\n"
            "No markdown. No explanation. Pure JSON only."
        ),
    ),
    ("human", "Filename: {filename}\nChunk {chunk_index}/{total_chunks}\n\n{text}"),
])

extract_claims_pipe = extract_claims_prompt | chunk_llm

async def extract_metadata(state: ReportState) -> ReportState:

    filenames = state["pdf_filenames"]
    texts = state["pdf_texts"]

    results = await asyncio.gather(*[
        extract_paper_metadata(text[:3000], filename)
        for text, filename in zip(texts, filenames)
    ])

    metadata_by_filename = dict(zip(filenames, results))
    return {**state, "metadata_by_filename": metadata_by_filename}




# ── Fan-out: one Send() per chunk across all PDFs ─────────────────────────────

def assign_chunk_workers(state: ReportState) -> list[Send]:
    sends = []
    metadata_by_filename = state["metadata_by_filename"]
    for i, text in enumerate(state["pdf_texts"]):
        filename = state["pdf_filenames"][i]
        metadata = metadata_by_filename.get(filename, {"paper_title": "", "author": ""}) 
        chunks = chunk_pdf_text(text, filename, metadata.get("paper_title", ""), metadata.get("author", ""))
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
            paper_title=item.get("paper_title") or chunk.get("known_paper_title") or "",
            pdf_filename=chunk["filename"],
            author=item.get("author") or chunk.get("known_author") or "",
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

async def _encode_in_batches(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Get embeddings from OpenAI's API in batches, instead of running a local
    model. No torch/CUDA/sentence-transformers dependency, tiny memory footprint."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = await _openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        # response.data is already ordered to match the input batch
        batch_embeddings = np.array([item.embedding for item in response.data])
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
        embeddings = await _encode_in_batches(texts, EMBEDDING_BATCH_SIZE)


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
        "Only include genuine disagreements or contrasting positions based on a similar topic discussed between papers. No markdown. Pure JSON."
    ),
    (
        "human",
        "Here are the attributed claims from each paper:\n{claims_json}\n\nIdentify the debates."
    ),
])

compare_viewpoints_pipe = compare_viewpoints_prompt | compare_llm 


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
external_sources_base_llm = ChatOpenAI(
    model="gpt-5-mini-2025-08-07",
    api_key=settings.openai_api_key,
    reasoning_effort="low",              
    model_kwargs={"text": {"verbosity": "low"}},
    max_completion_tokens=2048,
    streaming=False,                     
)
external_sources_llm = external_sources_base_llm.bind_tools(tools, tool_choice="required")
query_gen_llm = external_sources_base_llm.with_structured_output(SearchQueries)

external_sources_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You generate short academic search queries.\n\n"
        "Given the claims and debates below, generate 2-6 SHORT keyword search "
        "queries (3-6 words each) capturing the core CONCEPTS discussed — not "
        "full paper titles, not author names, not publication years, not source "
        "names like 'arXiv' or 'PubMed'. Think of these as search-engine queries.\n\n"
        "Example GOOD query: 'contrastive learning representation InfoNCE'.\n"
        "Example BAD query (too specific, returns zero results): "
        "'Contrastive Learning of Preferences with a Contextual InfoNCE Loss 2023'.\n\n"
        "Choose queries that would surface papers adding NEW information beyond "
        "what's already in the claims/debates below — not queries that just "
        "restate what's already known."
    ),
    (
        "human",
        (
            "ATTRIBUTED CLAIMS:\n"
            "{claims_json}\n\n"

            "IDENTIFIED DEBATES:\n"
            "{debates_json}\n\n"

            "Generate the search queries."
        )
    ),
])

external_sources_pipe = external_sources_prompt | external_sources_llm
query_gen_pipe = external_sources_prompt | query_gen_llm


async def find_external_sources(state: ReportState) -> ReportState:
    claims_by_paper: dict[str, list] = {}
    for c in state["claims"]:
        claims_by_paper.setdefault(c["paper_title"], []).append(c)
    slim_claims = {
        paper: [{"author": c["author"], "claim_text": c["claim_text"]} for c in claims[:5]]
        for paper, claims in claims_by_paper.items()
    }
    try:
        result = await query_gen_pipe.ainvoke({
            "claims_json": json.dumps(slim_claims, indent=2),
            "debates_json": json.dumps(state["debates"], indent=2),
        })
    except Exception as e:
        print(f"[find_external_sources] QUERY GENERATION FAILED: {e!r}", flush=True)
        traceback.print_exc()
        return {**state, "external_sources": ""}   # fail safe — report will just say no sources found

    queries = result.queries[:5]
    print(f"[find_external_sources] queries: {queries}", flush=True)
    tool_results = []
    for q in queries:
        for search_fn in (arxiv_search, pubmed_search):
            try:
                out = await search_fn.ainvoke({"query": q})
                print(f"[find_external_sources]   {search_fn.name}('{q}') → {len(out)} results", flush=True)
                tool_results.extend(out)
            except Exception as e:
                print(f"[find_external_sources] {search_fn.name} failed: {e!r}", flush=True)
                continue

    formatted = "\n".join(
        f"[{i+1}] **[{r['title']}]({r['link']})**  \n📚 {r['source']}"
        for i, r in enumerate(tool_results)
    )
    return {**state, "external_sources": formatted}


# ── Assemble Report ────────────────────────────────────────────────────────────
assemble_report_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are writing a structured academic research report.\n\n"

        "Your TOP priority is clarity, readability, and a simple but also professional presentation of the topics.\n\n"

        "FORMATTING RULES (VERY IMPORTANT):\n"
        "- Use Markdown headings (## for main sections, ### for subsections)\n"
        "- Use bullet points for lists instead of long paragraphs\n"
        "- Keep paragraphs short (2–4 lines max)\n"
        "- Highlight key concepts and main section titles such as overview, key claims, debates etc , using **bold**\n"
        "- Use clean spacing between sections\n"
        "- Avoid dense walls of text\n"
        "- Use emojis sparingly to improve readability (e.g., 🧠 📊 ⚠️)\n\n"

        "CITATION RULES:\n"
        "- Cite claims by author only, e.g. 'Sedrakyan et al.' — NEVER mention filenames, \n"
        "  storage IDs, 'PDF 1'/'PDF 2' labels, or anything resembling a file path.\n"
        "- If an author name is unknown or looks like a filename/ID rather than a real name, \n"
        "  refer to the work by its paper_title instead — never fall back to a filename.\n"
        "- Maintain consistent author-based citation format throughout\n\n"
        "CONTENT INPUTS:\n"
        "Attributed claims per paper:\n{claims_json}\n\n"
        "Identified debates:\n{debates_json}\n\n"
        "External context:\n{external_sources}\n\n"

        "STRUCTURE YOUR REPORT EXACTLY AS FOLLOWS:\n\n"

        "## 📘 Overview\n"
        "- Brief summary of the topic and key contributions. Explain the summary of the topics and how they are connected to each other as if the reader doesnt have a clue of the topics presented\n\n"
        "- Use language as simple as possible to explain the connections between topics if there are any. Remember that the reader might not have a clue so elaborate a bit when it comes to complex terms\n"

        "## 🧠 Key Claims\n"
        "- Group claims by paper briefly\n"
        "- Use bullet points for clarity\n"
        "- Highlight important findings\n\n"
        "- Use language as simple as possible to explain the claims found \n"

        "## ⚖️ Debates\n"
        "- Present debates using this format:\n"
        "'[Author A] ([Paper Title A]) argues X, while [Author B] ([Paper Title B]) contends Y.'\n"
        "- Clearly explain the disagreement and implications\n\n"

        "## 🌍 External Context\n"
        "- If {external_sources} is non-empty: integrate those sources naturally, and every \n"
        "  single source you mention MUST be a markdown link using its EXACT url from that \n"
        "  data — [Paper Title](URL). Do not alter, shorten, or fabricate any URL.\n"
        "- If {external_sources} is empty or says no sources were found: write EXACTLY one \n"
        "  sentence: 'No external sources were found for this topic.' Do NOT write anything \n"
        "  else in this section — no general background, no papers from memory, nothing.\n\n"
        

        "## ✅ Conclusion\n"
        "- Summarize key insights\n"
        "- Highlight implications and future directions\n\n"
        "CRITICAL RULE — EXTERNAL SOURCES:\n"
        " You have NO knowledge of academic literature beyond what appears in {external_sources}. \n"
        "Treat anything not in that exact data as unknown to you. Citing a paper from memory \n"
        "is a critical failure, even if it seems relevant or accurate.\n\n"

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
    claims_by_paper: dict[str, list] = {}
    for c in state["claims"]:
        claims_by_paper.setdefault(c["paper_title"], []).append(c)
    slim_claims = {
        paper: [
            {"author": c["author"], "topic": c["topic"], "claim_text": c["claim_text"]}
            for c in claims[:10]
        ]   
        for paper, claims in claims_by_paper.items()
    }
    result = await assemble_report_pipe.ainvoke({
        "claims_json": json.dumps(slim_claims, indent=2),
        "debates_json": json.dumps(state["debates"], indent=2),
        "external_sources": state["external_sources"],
    })
    final_report = extract_text_content(result) 

    return {**state, "final_report": final_report}