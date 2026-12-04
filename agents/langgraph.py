from langgraph.graph import StateGraph, END, START
from .state import ReportState
from agents.nodes import (
    extract_metadata,
    assign_chunk_workers,
    chunk_worker,
    compare_viewpoints,
    find_external_sources,
    assemble_report,
    deduplicate_claims,
    extract_gaps
)

def build_report_graph():
    graph = StateGraph(ReportState)
    
    graph.add_node("extract_metadata", extract_metadata)
    graph.add_node("chunk_worker", chunk_worker)
    graph.add_node("extract_gaps", extract_gaps)
    graph.add_node("deduplicate_claims", deduplicate_claims)  
    graph.add_node("compare_viewpoints", compare_viewpoints)
    graph.add_node("find_external_sources", find_external_sources)
    graph.add_node("assemble_report", assemble_report)


    graph.add_edge(START, "extract_metadata")
    
    graph.add_conditional_edges(
        "extract_metadata",
        assign_chunk_workers,
        ["chunk_worker"]   # all Send() targets must be listed here
    )


    graph.add_edge("chunk_worker", "deduplicate_claims")       
    graph.add_edge("deduplicate_claims", "extract_gaps")
    graph.add_edge("extract_gaps", "compare_viewpoints")
    graph.add_edge("compare_viewpoints", "find_external_sources")
    graph.add_edge("find_external_sources", "assemble_report")
    graph.add_edge("assemble_report", END)

    return graph.compile() 