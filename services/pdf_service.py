import httpx
import pdfplumber
import io
from urllib.parse import urlparse
import os
import re
from agents.state import PdfChunk
from services.convex_client import convex_query

CHUNK_SIZE = 8000
CHUNK_OVERLAP = 300

def chunk_pdf_text(text: str, filename: str) -> list[PdfChunk]:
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
    texts = []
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