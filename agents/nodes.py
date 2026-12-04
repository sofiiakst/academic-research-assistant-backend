from agents.state import ReportState, Claim, Debate, ChunkWorkerState, Gap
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
from openai import RateLimitError    

import numpy as np
from services.pdf_service import extract_paper_metadata, chunk_pdf_text, extract_gap_sections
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
def parse_json(text: str, default):
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        print(f"[parse_json] failed, raw output: {text[:300]!r}", flush=True)
        return default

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
    max_completion_tokens=6000,
    streaming=True,                      
)


chunk_llm = ChatOpenAI(
    model="gpt-5-mini-2025-08-07",
    api_key=settings.openai_api_key,
    reasoning_effort="low",
    max_completion_tokens=2048,
    streaming=False,   
)

gap_llm = ChatOpenAI(
    model="gpt-5-mini-2025-08-07",
    api_key=settings.openai_api_key,
    reasoning_effort="low",
    max_completion_tokens=3072,
    streaming=False,
)

compare_llm = ChatOpenAI(
    model="gpt-5-mini-2025-08-07",
    api_key=settings.openai_api_key,
    reasoning_effort="low",
    max_completion_tokens=4096,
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

extract_gaps_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are reading the Discussion / Limitations / Future Work / Conclusion parts of an "
        "academic paper (or, if flagged below, the final part of the paper).\n"
        "Fallback text only: {fallback_note}\n\n"
        "Extract what a future researcher should pay attention to: limitations, unsolved problems, "
        "assumptions that may not hold, untested conditions, and future work the authors propose.\n"
        "Return ONLY a JSON array of MAXIMUM 5 DISTINCT items, most important first. Each item:\n"
        "- 'gap_type': 'limitation' | 'future_work' | 'unsolved_problem' | 'assumption'\n"
        "- 'gap_text': one specific self-contained sentence naming the method, data, population or "
        "condition involved (no vague 'more research is needed')\n"
        "- 'stated': true if the authors say it, false if you infer it from what they describe\n"
        "Prefer stated items. Do not repeat the paper's claims or results as gaps. "
        "If there is nothing, return []. No markdown."
    ),
    ("human", "Paper: {title}\n\n{text}"),
])
extract_gaps_pipe = extract_gaps_prompt | gap_llm

async def extract_gaps(state: ReportState) -> ReportState:
    meta = state["metadata_by_filename"]

    async def one(text: str, filename: str) -> list[Gap]:
        section_text, fallback = extract_gap_sections(text)
        if not section_text.strip():
            return []
        m = meta.get(filename, {})
        title, author = m.get("paper_title", ""), m.get("author", "")
        try:
            result = await _invoke_with_retry(extract_gaps_pipe, {
                "title": title or filename,
                "text": section_text,
                "fallback_note": (
                    "No discussion/limitations headings were found, so this is the end of the paper; "
                    "be conservative and mark uncertain items stated=false."
                    if fallback else "not applicable"
                ),
            })
        except Exception as e:
            print(f"[extract_gaps] failed for {filename}: {e!r}", flush=True)
            return []
        parsed = parse_json(extract_text_content(result), [])
        if isinstance(parsed, dict):
            parsed = parsed.get("gaps", [])
        return [
            Gap(
                paper_title=title,
                pdf_filename=filename,
                author=author,
                gap_type=item.get("gap_type", "limitation"),
                gap_text=item["gap_text"],
                stated=bool(item.get("stated", False)),
            )
            for item in parsed
            if isinstance(item, dict) and item.get("gap_text")
        ][:5]

    per_paper = await asyncio.gather(*[
        one(t, f) for t, f in zip(state["pdf_texts"], state["pdf_filenames"])
    ])
    return {**state, "gaps": [g for gs in per_paper for g in gs]}



# ── Compare Viewpoints ─────────────────────────────────────────────────────────
# Replace your whole current section (prompt + pipe + function) with this block.
# Requires parse_json() from the earlier changes file.

compare_viewpoints_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an academic research assistant analysing how a set of papers relate to each other.\n\n"

        "INPUT: for each paper you get its claims and its gaps. The gaps come from the authors' own "
        "Discussion / Limitations / Future Work sections ('stated': true means the authors said it "
        "explicitly, false means it was inferred).\n\n"

        "STEP 1 - DOMAIN. Classify the overall domain as exactly one of:\n"
        "- 'technical' (CS, engineering, mathematics, physics)\n"
        "- 'biomedical' (biology, medicine, clinical, life sciences)\n"
        "- 'conceptual' (social science, humanities, theory, policy)\n\n"

        "STEP 2 - RELATIONS. Find relations between DIFFERENT papers. Each relation has a 'type':\n"
        "- 'covers_weakness': one paper's method or result addresses a gap or limitation of another. "
        "'from_paper' = the paper that supplies the fix, 'to_paper' = the paper whose weakness is covered.\n"
        "- 'updates': one paper's findings refine, correct or supersede the other's. Use this INSTEAD of "
        "a debate when the domain is technical or biomedical and the papers disagree. "
        "'from_paper' = the updating paper, 'to_paper' = the paper being updated.\n"
        "- 'shared_unsolved': a problem that two or more papers raise and none of them solves. "
        "Leave 'to_paper' empty.\n"
        "- 'contrasting_view': a genuine difference of position. ONLY allowed when the domain is 'conceptual'.\n"
        "Each relation has: 'type', 'topic', 'from_paper', 'to_paper', and 'description' "
        "(1-3 plain sentences saying exactly what is covered, updated or shared).\n"
        "Only include relations that the given text supports. Do not invent links.\n\n"

        "STEP 3 - UNRESOLVED. List problems that remain open across this set of papers. "
        "A gap is unresolved ONLY if no OTHER paper's claims address it, so check every other paper's "
        "claims before listing it. Weigh author-stated gaps above inferred ones, merge near-identical "
        "gaps from different papers into one item, and list at most 6, most important first. "
        "Each item has 'problem' (one specific sentence) and 'papers' (titles of the papers that raise it).\n\n"

        "OUTPUT: return ONLY one JSON object with exactly these keys: 'domain', 'relations', 'unresolved'. "
        "No markdown, no explanation."
    ),
    (
        "human",
        "Papers with their claims and gaps:\n{papers_json}\n\nAnalyse them."
    ),
])

compare_viewpoints_pipe = compare_viewpoints_prompt | compare_llm


async def compare_viewpoints(state: ReportState) -> ReportState:
    papers: dict[str, dict] = {}
    for c in state["claims"]:
        p = papers.setdefault(c["paper_title"], {"claims": [], "gaps": []})
        if len(p["claims"]) < 8:
            p["claims"].append({"author": c["author"], "claim_text": c["claim_text"]})
    for g in state.get("gaps", []):
        p = papers.setdefault(g["paper_title"], {"claims": [], "gaps": []})
        if len(p["gaps"]) < 6:
            p["gaps"].append({"type": g["gap_type"], "text": g["gap_text"], "stated": g["stated"]})

    # Single paper: nothing to compare, but its gaps still drive the external search.
    if len(papers) < 2:
        only_gaps = [
            {"problem": g["gap_text"], "papers": [g["paper_title"]]}
            for g in state.get("gaps", [])
        ][:6]
        return {**state, "domain": "conceptual", "relations": [], "unresolved": only_gaps}

    result = await compare_viewpoints_pipe.ainvoke({"papers_json": json.dumps(papers, indent=2)})
    parsed = parse_json(extract_text_content(result), {})
    if not isinstance(parsed, dict):
        parsed = {}

    domain = parsed.get("domain")
    if domain not in ("technical", "biomedical", "conceptual"):
        domain = "conceptual"

    relations = [r for r in parsed.get("relations", []) if isinstance(r, dict)]
    if domain != "conceptual":   # enforce: no debates in technical/biomedical fields
        for r in relations:
            if r.get("type") == "contrasting_view":
                r["type"] = "updates"

    unresolved = [
        u for u in parsed.get("unresolved", [])
        if isinstance(u, dict) and u.get("problem")
    ]

    return {**state, "domain": domain, "relations": relations, "unresolved": unresolved}



# ── (B) External Sources ──────────────────────────────────────────────────────────
# Goal: find papers that could SOLVE the problems the provided papers leave open.
# The old tool-binding LLM (external_sources_llm / external_sources_pipe) was never used
# and is removed. Search is driven by state["unresolved"], not by claims/debates.

class ProblemQuery(BaseModel):
    problem: str = Field(..., description="The open problem this query targets, one short sentence.")
    query: str = Field(
        ...,
        description=(
            "3-6 keyword search query naming the core concepts, methods or conditions "
            "needed to SOLVE that problem. No paper titles, author names, years, or the words "
            "'arXiv'/'PubMed'."
        ),
    )

class SearchQueries(BaseModel):
    items: list[ProblemQuery] = Field(..., min_length=1, max_length=5)


external_sources_base_llm = ChatOpenAI(
    model="gpt-5-mini-2025-08-07",
    api_key=settings.openai_api_key,
    reasoning_effort="low",
    model_kwargs={"text": {"verbosity": "low"}},
    max_completion_tokens=2048,
    streaming=False,
)
query_gen_llm = external_sources_base_llm.with_structured_output(SearchQueries)

external_sources_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You write academic search queries that look for papers which SOLVE or ADDRESS "
        "specific open problems.\n\n"
        "You receive the research field and a list of unresolved problems. These are problems "
        "that the user's own papers leave open, so searching for the user's papers' general "
        "topic is useless. Search for the missing solution.\n\n"
        "For each of the (up to 5) most important problems write exactly ONE query:\n"
        "- 3-6 keywords, in the vocabulary researchers would use in a title or abstract\n"
        "- name the method, condition, data type or phenomenon needed to address the problem\n"
        "- never include paper titles, author names, years, or 'arXiv'/'PubMed'\n\n"
        "GOOD: 'domain adaptation small sample robustness'\n"
        "BAD (too specific, returns nothing): "
        "'Contrastive Learning of Preferences with a Contextual InfoNCE Loss 2023'\n"
        "BAD (just restates the topic): 'contrastive learning'"
    ),
    (
        "human",
        "Field: {domain}\n\n"
        "UNRESOLVED PROBLEMS:\n{unresolved_json}\n\n"
        "Generate the queries."
    ),
])
query_gen_pipe = external_sources_prompt | query_gen_llm


def _search_tools_for(domain: str):
    if domain == "technical":
        return (arxiv_search,)
    if domain == "biomedical":
        return (pubmed_search, arxiv_search)
    return (arxiv_search, pubmed_search)


async def find_external_sources(state: ReportState) -> ReportState:
    domain = state.get("domain", "conceptual")

    # Prefer the cross-paper unresolved list; fall back to raw gaps if it is empty.
    unresolved = state.get("unresolved") or [
        {"problem": g["gap_text"], "papers": [g["paper_title"]]}
        for g in state.get("gaps", [])[:6]
    ]
    if not unresolved:
        return {**state, "external_sources": ""}

    try:
        result = await query_gen_pipe.ainvoke({
            "domain": domain,
            "unresolved_json": json.dumps(unresolved, indent=2),
        })
    except Exception as e:
        print(f"[find_external_sources] QUERY GENERATION FAILED: {e!r}", flush=True)
        traceback.print_exc()
        return {**state, "external_sources": ""}   # fail safe: report says no sources found

    items = result.items[:5]
    print(f"[find_external_sources] domain={domain} queries={[i.query for i in items]}", flush=True)

    async def run(search_fn, q: str) -> list[dict]:
        try:
            out = await search_fn.ainvoke({"query": q})
            print(f"[find_external_sources]   {search_fn.name}('{q}') -> {len(out)}", flush=True)
            return out
        except Exception as e:
            print(f"[find_external_sources] {search_fn.name} failed: {e!r}", flush=True)
            return []

    jobs = [(it, run(fn, it.query)) for it in items for fn in _search_tools_for(domain)]
    outputs = await asyncio.gather(*[j for _, j in jobs])

    # Group by problem, dedupe by link, keep one global numbering
    seen: set[str] = set()
    grouped: dict[str, list[dict]] = {}
    for (it, _), out in zip(jobs, outputs):
        for r in out:
            if r["link"] in seen:
                continue
            seen.add(r["link"])
            grouped.setdefault(it.problem, []).append(r)

    n, blocks = 0, []
    for problem, results in grouped.items():
        lines = []
        for r in results:
            n += 1
            lines.append(f"[{n}] **[{r['title']}]({r['link']})**  \n📚 {r['source']}")
        blocks.append(f"### Open problem: {problem}\n" + "\n".join(lines))

    return {**state, "external_sources": "\n\n".join(blocks)}


# ── (C) Assemble Report ───────────────────────────────────────────────────────────
# Raise the report model budget: the report now has more sections than before.
# llm = ChatOpenAI(..., max_completion_tokens=6000, ...)

assemble_report_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are writing a structured academic research report about a set of papers.\n\n"

        "Your TOP priority is clarity, readability, and a simple but professional presentation. "
        "The reader may be a student who is new to these topics.\n\n"

        "FORMATTING RULES (VERY IMPORTANT):\n"
        "- Use Markdown headings (## for main sections, ### for subsections)\n"
        "- Use bullet points instead of long paragraphs\n"
        "- Keep paragraphs short (2-4 lines max)\n"
        "- Use **bold** for key concepts\n"
        "- Leave clean spacing between sections; avoid walls of text\n"
        "- Use emojis sparingly to improve readability\n\n"

        "CITATION RULES:\n"
        "- Refer to a paper by its author, e.g. 'Sedrakyan et al.', using the 'author' fields you are given.\n"
        "- If the author is unknown or looks like a filename/ID, use the paper_title instead.\n"
        "- NEVER mention filenames, storage IDs, 'PDF 1'/'PDF 2' labels, or anything resembling a file path.\n"
        "- Keep the citation format consistent throughout.\n\n"

        "INPUTS you receive in the user message:\n"
        "- claims per paper\n"
        "- gaps per paper (limitations, open problems and future work from the authors' own "
        "Discussion/Limitations/Conclusion sections; 'stated': true means the authors said it, "
        "false means it was inferred)\n"
        "- relations between papers, each with a 'type' (covers_weakness, updates, shared_unsolved, "
        "contrasting_view), plus from_paper/to_paper titles and a description\n"
        "- unresolved problems that none of the papers solves\n"
        "- external sources, grouped by the open problem they were searched for\n"
        "- the research domain: {domain}\n\n"

        "STRUCTURE YOUR REPORT EXACTLY AS FOLLOWS:\n\n"

        "## 📘 Overview\n"
        "- Briefly summarize what each paper is about and how the papers connect, as if the reader "
        "has no background. Use the simplest language you can and explain complex terms in a few words.\n\n"

        "## 🧠 Key Claims\n"
        "- Group by paper; short bullets; highlight the important findings in simple language.\n\n"

        "## 🕳️ Gaps & Open Problems (per paper)\n"
        "- For each paper, bullet its limitations, unsolved problems and suggested future work.\n"
        "- Add '(stated by the authors)' or '(inferred)' to each bullet using the 'stated' field.\n"
        "- In a few words, say why each gap matters for someone continuing this research.\n"
        "- If a paper has no gaps in the input, write one line saying none were identified.\n\n"

        "## 🔗 How the Papers Relate\n"
        "- Use only the relations you were given; do not invent any.\n"
        "- 'covers_weakness': say which paper strengthens which, and exactly what it fixes.\n"
        "- 'updates': describe it as one paper refining or updating the other, NOT as a debate or "
        "disagreement, and say under what conditions the newer finding applies.\n"
        "- 'shared_unsolved': say that these papers all leave this problem open.\n"
        "- 'contrasting_view' (only when clearly exists between papers) present it as "
        "'[Author A] ([Paper Title A]) argues X, while [Author B] ([Paper Title B]) contends Y.' "
        "and explain the implications.\n"
        "- If there are no relations, write ONE sentence saying the papers do not meaningfully "
        "complement or update each other.\n\n"

        "## 🚧 Still Unresolved\n"
        "- Bullet the unresolved problems given to you, naming which papers raise each one.\n"
        "- Do not repeat the per-paper gap bullets word for word; focus on what remains open across the set.\n"
        "- If the list is empty, write ONE sentence saying no cross-paper open problems were identified.\n\n"

        "## 🌍 External Context\n"
        "- If the external sources text below is non-empty: it is grouped by open problem. "
        "For each problem, name the listed papers that may help address it, as markdown links "
        "[Paper Title](URL) using the EXACT url given. Never alter, shorten or fabricate a URL.\n"
        "- You only have titles, so say 'may help address' or 'looks relevant to'. "
        "Never claim a source solves the problem or describe its findings.\n"
        "- If the external sources text is empty: write EXACTLY one sentence: "
        "'No external sources were found for this topic.' Nothing else in this section.\n\n"

        "## ✅ Conclusion\n"
        "- Summarize key insights, the most important open problems, and suggested next research directions.\n\n"

        "CRITICAL RULE - EXTERNAL SOURCES:\n"
        "You have NO knowledge of academic literature beyond what appears in the external sources "
        "text. Citing a paper that is not in that text is a critical failure, even if it seems "
        "relevant or accurate.\n\n"

        "FINAL INSTRUCTIONS:\n"
        "- Make the report visually clean and easy to scan\n"
        "- Make sure the final sentence is complete (no truncation)\n"
        "- Do NOT output internal IDs, JSON, or raw data structures\n"
        "- Produce a polished, publication-quality report\n"
    ),
    (
        "human",
        "Claims per paper:\n{claims_json}\n\n"
        "Gaps per paper:\n{gaps_json}\n\n"
        "Relations between papers:\n{relations_json}\n\n"
        "Unresolved problems:\n{unresolved_json}\n\n"
        "External sources:\n{external_sources}\n\n"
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

    gaps_by_paper: dict[str, dict] = {}
    for g in state.get("gaps", []):
        entry = gaps_by_paper.setdefault(g["paper_title"], {"author": g["author"], "gaps": []})
        if len(entry["gaps"]) < 8:
            entry["gaps"].append({"type": g["gap_type"], "text": g["gap_text"], "stated": g["stated"]})

    result = await assemble_report_pipe.ainvoke({
        "domain": state.get("domain", "conceptual"),
        "claims_json": json.dumps(slim_claims, indent=2),
        "gaps_json": json.dumps(gaps_by_paper, indent=2),
        "relations_json": json.dumps(state.get("relations", []), indent=2),
        "unresolved_json": json.dumps(state.get("unresolved", []), indent=2),
        "external_sources": state.get("external_sources", ""),
    })
    return {**state, "final_report": extract_text_content(result)}