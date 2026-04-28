from langgraph.graph import StateGraph, END, START
from .state import ReportState
from agents.nodes import (
    assign_chunk_workers,
    chunk_worker,
    compare_viewpoints,
    find_external_sources,
    assemble_report,
    deduplicate_claims
)

def build_report_graph():
    graph = StateGraph(ReportState)

    graph.add_node("chunk_worker", chunk_worker)
    graph.add_node("deduplicate_claims", deduplicate_claims)  
    graph.add_node("compare_viewpoints", compare_viewpoints)
    graph.add_node("find_external_sources", find_external_sources)
    graph.add_node("assemble_report", assemble_report)

    # assign_chunk_workers is a conditional edge — returns list of Send()
    # LangGraph fires all of them in parallel then waits for all to finish
    
    graph.add_conditional_edges(
        START,
        assign_chunk_workers,
        ["chunk_worker"]   # all Send() targets must be listed here
    )

    # After ALL chunk_workers finish, claims are merged via operator.add
    graph.add_edge("chunk_worker", "deduplicate_claims")       # ← new edge
    graph.add_edge("deduplicate_claims", "compare_viewpoints") # ← replaces old direct edge
    graph.add_edge("compare_viewpoints", "find_external_sources")
    graph.add_edge("find_external_sources", "assemble_report")
    graph.add_edge("assemble_report", END)

    return graph.compile()