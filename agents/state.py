from typing import TypedDict, Annotated
import operator
from langchain_core.messages import BaseMessage

class PdfChunk(TypedDict):
    filename: str       # e.g. "vaswani_2017.pdf"
    chunk_index: int             # e.g. "Vaswani et al."
    total_chunks: int         # the actual extracted claim
    text: str 

class Claim(TypedDict):
    paper_title: str        # e.g. "Attention Is All You Need"
    pdf_filename: str       # e.g. "vaswani_2017.pdf"
    author: str             # e.g. "Vaswani et al."
    claim_text: str         # the actual extracted claim
    page_hint: str   
    topic: str 
class Gap(TypedDict):
    paper_title: str
    pdf_filename: str
    author: str
    gap_type: str      # limitation | future_work | unsolved_problem | assumption
    gap_text: str
    stated: bool        

class Debate(TypedDict):
    topic: str              # the thing being debated
    positions: list[dict]
    
    
class ChunkWorkerState(TypedDict):
    chunk: PdfChunk
    claims: Annotated[list[Claim], operator.add]   # [{"paper_title": ..., "author": ..., "argument": ...}]

class ReportState(TypedDict):
    chat_id: str
    pdf_texts: list[str]        # raw text, indexed same order as pdf_filenames
    pdf_filenames: list[str]    # e.g. ["vaswani_2017.pdf", "bert_2019.pdf"]
    claims: Annotated[list[Claim], operator.add] 
    debates: list[Debate]
    external_sources: str       # prose summary from web search
    final_report: str
    metadata_by_filename: dict[str, dict]
    gaps: list[Gap]
    domain: str
    relations: list[dict]
    unresolved: list[dict]

class ChatState(TypedDict):
    chat_id: str
    messages: Annotated[list[BaseMessage], operator.add]  # full conversation
    pdf_context: str       # extracted text from any attached PDFs
    final_answer: str
      
class MethodsState(TypedDict):
    chat_id: str
    pdf_texts: list[str]
    pdf_filenames: list[str]
    metadata_by_filename: dict[str, dict]
    method_profiles: list[dict]     # one structured profile per paper
    comparison: dict                # shared foundations + methodological differences
    final_guide: str
    equation_explanations: list[dict]
    guide_ok: bool
    analysis_failures: list[str]
    