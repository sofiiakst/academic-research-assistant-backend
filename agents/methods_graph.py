from langgraph.graph import StateGraph, START, END
from agents.state import MethodsState
from agents.nodes import extract_metadata
from agents.methods_nodes import analyze_methods, compare_methods, assemble_methods_guide,  explain_equations


def build_methods_graph():
    graph = StateGraph(MethodsState)

    graph.add_node("extract_metadata", extract_metadata)
    graph.add_node("analyze_methods", analyze_methods)
    graph.add_node("explain_equations", explain_equations)
    graph.add_node("compare_methods", compare_methods)
    graph.add_node("assemble_methods_guide", assemble_methods_guide)

    graph.add_edge(START, "extract_metadata")
    graph.add_edge("extract_metadata", "analyze_methods")
    graph.add_edge("analyze_methods", "explain_equations")
    graph.add_edge("explain_equations", "compare_methods")
    graph.add_edge("compare_methods", "assemble_methods_guide")
    graph.add_edge("assemble_methods_guide", END)

    return graph.compile()