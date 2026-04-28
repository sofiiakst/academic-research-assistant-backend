from langgraph.graph import StateGraph, START, END
from agents.state import ChatState
from agents.chat_nodes import answer_question

def build_chat_graph():
    graph = StateGraph(ChatState)

    graph.add_node("answer_question", answer_question)

    graph.add_edge(START, "answer_question")
    graph.add_edge("answer_question", END)

    return graph.compile()