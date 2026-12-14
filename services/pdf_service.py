import httpx
import pdfplumber
import io
from urllib.parse import urlparse
import os
import re
from agents.state import PdfChunk
from services.convex_client import convex_query
from langchain_openai import ChatOpenAI
from config import settings
import json

CHUNK_SIZE = 8000
CHUNK_OVERLAP = 300

metadata_llm = ChatOpenAI(
    model="gpt-4o-mini-2024-07-18",
    api_key=settings.openai_api_key,
    temperature=0,
    max_tokens=256,       
    streaming=False,
)

def extract_text_content(result) -> str:
    content = result.content
    if isinstance(content, str):
        return content.strip()
    elif isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    return ""

async def extract_paper_metadata(first_page_text: str, filename: str) -> dict:
    result = await metadata_llm.ainvoke([
        ("system",
         "Extract the paper's title and primary author(s) from this first-page "
         "text. Return ONLY JSON: {\"paper_title\": \"...\", \"author\": \"...\"}. "
         "If genuinely not determinable, use the filename-derived fallback given."),
        ("human", f"Filename: {filename}\n\nFirst page text:\n{first_page_text[:3000]}")
    ])
    text = extract_text_content(result).strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"paper_title": "", "author": ""}

def chunk_pdf_text(text: str, filename: str , paper_title: str = "", author: str = "") -> list[PdfChunk]:
    # Split at natural section boundaries first
    # (double newlines, lines that look like headers)
    section_pattern = re.compile(r'\n{2,}|(?=\n[A-Z][^\n]{0,60}\n)')
    segments = section_pattern.split(text)

    # Re-join segments into chunks that respect CHUNK_SIZE
    chunks = []
    current = ""
    index = 0

    for segment in segments:
        if len(current) + len(segment) > CHUNK_SIZE:
            if current:
                chunks.append(PdfChunk(
                    filename=filename,
                    chunk_index=index,
                    total_chunks=0,
                    text=current[-CHUNK_OVERLAP:] + segment  # carry overlap
                    if index > 0 else current,
                ))
                index += 1
            current = segment
        else:
            current += "\n\n" + segment

    # Don't drop the last chunk
    if current.strip():
        chunks.append(PdfChunk(
            filename=filename,
            chunk_index=index,
            total_chunks=0,
            text=current,
        ))

    # Backfill total
    total = len(chunks)
    for c in chunks:
        c["total_chunks"] = total
        c["known_paper_title"] = paper_title   
        c["known_author"] = author  

    return chunks

async def download_and_extract(url: str) -> str:
    async with httpx.AsyncClient() as client:
        res = await client.get(url)
        res.raise_for_status()
    
    with pdfplumber.open(io.BytesIO(res.content)) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def extract_storage_id(url: str) -> str:
    path = urlparse(url).path
    return os.path.basename(path)

async def get_filenames_from_convex(storage_ids: list[str]) -> dict[str, str]:
    result = await convex_query("pdfs:getByStorageIds", {
        "storageIds": storage_ids
    })

    # expected shape:
    # [{ storageId: "...", fileName: "paper.pdf" }]
    return {item["storageId"]: item["fileName"] for item in result}

async def extract_all_pdfs(urls: list[str]) -> tuple[list[str], list[str]]:
    texts, filenames = [], []
    storage_ids = [extract_storage_id(url) for url in urls]
    id_to_filename = await get_filenames_from_convex(storage_ids)

    filenames = []

    for url in urls:
        storage_id = extract_storage_id(url)

        text = await download_and_extract(url)
        texts.append(text)

        filenames.append(
            id_to_filename.get(storage_id, f"unknown_{storage_id}.pdf")
        )

    return texts, filenames

_NUM = r"(?:\d+(?:\.\d+)*\.?|[IVX]+\.|[A-Z]\.)?"
_HEADING_LINE = re.compile(rf"^\s*{_NUM}\s*([A-Za-z][A-Za-z ,:&/\-]{{1,70}})\s*$")
_TOP_LEVEL = re.compile(r"^\s*(?:\d+\.?|[IVX]+\.)\s+[A-Z][A-Za-z ,:&/\-]{1,70}\s*$")
_STRIP_NUM = re.compile(r"^\s*(?:\d+(?:\.\d+)*\.?|[IVX]+\.|[A-Z]\.)\s+")
_GAP_HEADING = re.compile(
    r"(discussion|limitations?|future\s+(work|research|directions?)|open\s+(problems|questions|challenges)|"
    r"threats\s+to\s+validity|concluding\s+remarks|conclusions?|outlook|caveats)",
    re.I,
)
_STOP_HEADING = re.compile(
    r"^(references|bibliography|acknowledge?ments?|appendix|appendices|supplementary.*)$", re.I
)


def _heading_title(line: str) -> str | None:
    if len(line) > 80:
        return None
    m = _HEADING_LINE.match(line)
    return m.group(1).strip() if m else None


def extract_gap_sections(
    text: str, per_section: int = 5000, total: int = 12000, fallback_tail: int = 6000
) -> tuple[str, bool]:
    
    lines = text.split("\n")

    # Cut references/acknowledgements/appendix (only looked for in the second half of the paper)
    cut = len(lines)
    for i in range(len(lines) // 2, len(lines)):
        if _STOP_HEADING.match(_STRIP_NUM.sub("", lines[i].strip())):
            cut = i
            break
    body = lines[:cut]

    sections, i = [], 0
    while i < len(body):
        title = _heading_title(body[i])
        if title and len(title.split()) <= 8 and _GAP_HEADING.search(title):
            j, size = i + 1, 0
            while j < len(body) and size < per_section:
                if _TOP_LEVEL.match(body[j]):      # next top-level heading ends this section
                    break
                size += len(body[j]) + 1
                j += 1
            sections.append("\n".join(body[i:j])[:per_section])
            i = j
        else:
            i += 1

    if sections:
        return "\n\n".join(sections)[:total], False
    return "\n".join(body)[-fallback_tail:], True

_REF_HEADING = re.compile(r"^(references|bibliography)$", re.I)
_END_HEADING = re.compile(
    r"^(results?(\s+and\s+discussion)?|discussion|conclusions?|references|bibliography|"
    r"acknowledge?ments?|appendix|appendices|supplementary.*)$",
    re.I,
)
_METHOD_HEADING = re.compile(
    r"(methods?|methodology|materials?\s+and\s+methods?|experimental\s+(setup|design|procedures?)|"
    r"study\s+design|proposed\s+(method|approach|model)|approach|models?|"
    r"problem\s+(formulation|statement|setup)|preliminaries|theoretical\s+(framework|background)|"
    r"statistical\s+analys[ei]s|data\s+analysis|implementation(\s+details)?|experiments?|simulations?)",
    re.I,
)
_DATA_HEADING = re.compile(
    r"(data(\s+and\s+(code|materials?))?\s+availability|availability\s+of\s+(data|materials)|"
    r"code\s+availability|datasets?|data\s+(sources?|collection)|study\s+population|participants)",
    re.I,
)
_DATA_CUES = re.compile(
    r"(data(sets?)?\s+(are|is|were|was|will\s+be)\s+(publicly\s+)?(available|accessible|provided|deposited)|"
    r"available\s+(upon|on)\s+(reasonable\s+)?request|publicly\s+available|open[- ]access|freely\s+available|"
    r"github\.com|zenodo|figshare|dryad|osf\.io|kaggle|huggingface|physionet|dbgap|accession|"
    r"ethic(s|al)\s+(approval|committee)|institutional\s+review|informed\s+consent|"
    r"obtained\s+from|collected\s+(from|by|at)|restricted|proprietary|confidential)",
    re.I,
)


def _collect_sections(lines: list[str], heading_re, per_section: int, total: int) -> str:
    sections, i = [], 0
    while i < len(lines):
        title = _heading_title(lines[i])
        if title and len(title.split()) <= 8 and heading_re.search(title):
            j, size = i + 1, 0
            while j < len(lines) and size < per_section:
                stripped = _STRIP_NUM.sub("", lines[j].strip())
                if _TOP_LEVEL.match(lines[j]) or _END_HEADING.match(stripped):
                    break
                size += len(lines[j]) + 1
                j += 1
            sections.append("\n".join(lines[i:j])[:per_section])
            i = max(j, i + 1)
        else:
            i += 1
    return "\n\n".join(sections)[:total]


def extract_method_sections(
    text: str, methods_total: int = 16000, data_total: int = 4000, fallback_len: int = 9000
) -> tuple[str, str, bool]:
    """Return (methods_text, data_text, used_fallback).

    methods_text: Methods / Model / Experimental setup / Statistical analysis style sections.
    data_text: Data availability / Datasets / Participants sections PLUS any lines anywhere in the
               paper that mention where data came from, how to access it, or restrictions.
    Fallback (no method headings found): a slice from the first sixth of the paper onward.
    """
    lines = text.split("\n")

    cut = len(lines)                       # drop the reference list only
    for i in range(len(lines) // 2, len(lines)):
        if _REF_HEADING.match(_STRIP_NUM.sub("", lines[i].strip())):
            cut = i
            break
    body = lines[:cut]

    methods = _collect_sections(body, _METHOD_HEADING, 12000, methods_total)
    used_fallback = False
    if not methods.strip():
        flat = "\n".join(body)
        start = len(flat) // 6
        methods = flat[start : start + fallback_len]
        used_fallback = True

    data = _collect_sections(body, _DATA_HEADING, 2500, data_total)

    cue_chunks, seen = [], set()
    for idx, line in enumerate(body):
        if _DATA_CUES.search(line):
            chunk = " ".join(l.strip() for l in body[max(0, idx - 1) : idx + 2])
            if chunk not in seen:
                seen.add(chunk)
                cue_chunks.append(chunk)
    cues = "\n".join(cue_chunks)[:1500]

    data_text = data
    if cues:
        data_text += "\n\nLines mentioning data origin or access:\n" + cues
    return methods, data_text.strip(), used_fallback

_REF_HEADING = re.compile(
    r"^(references|bibliography|literature\s+cited|works\s+cited|reference\s+list)$", re.I
)
_APPENDIX_HEADING = re.compile(
    r"^(appendix|appendices|supplementary.*|supporting\s+information)$", re.I
)


def extract_reference_section(
    text: str, max_chars: int = 60000, fallback_len: int = 20000
) -> tuple[str, bool]:
    """Return (reference_text, used_fallback).

    Finds the References / Bibliography heading in the second half of the paper and takes everything
    after it up to an Appendix or Supplementary heading. If no heading is found, falls back to the last
    part of the paper (the flag is returned so the guide can say the bibliography was not located).
    """
    lines = text.split("\n")
    start = None
    for i in range(len(lines) // 2, len(lines)):
        if _REF_HEADING.match(_STRIP_NUM.sub("", lines[i].strip())):
            start = i + 1
            break
    if start is None:
        return text[-fallback_len:], True

    end = len(lines)
    for j in range(start, len(lines)):
        if _APPENDIX_HEADING.match(_STRIP_NUM.sub("", lines[j].strip())):
            end = j
            break
    return "\n".join(lines[start:end])[:max_chars], False