from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from src.config import GEMINI_API_KEY, GEMINI_MODEL
from src.models import AgentState
from src.rag import retrieve

def get_llm():
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
    )

def call_llm(system: str, prompt: str) -> str:
    response = get_llm().invoke([
        SystemMessage(content=system),
        HumanMessage(content=prompt),
    ])
    content = response.content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(str(block))
        return "".join(parts)
    return str(content)

def analyze_intent(state: AgentState):
    q = state["question"].lower()
    if any(x in q for x in ["compare", "comparison", "difference", "versus", "vs "]):
        intent = "compare"
    elif any(x in q for x in ["research gap", "research gaps", "gap in", "future research"]):
        intent = "gap"
    elif any(x in q for x in ["quiz", "mcq", "multiple choice", "test me"]):
        intent = "quiz"
    elif any(x in q for x in ["summarize", "summary", "summary of", "key points"]):
        intent = "summary"
    else:
        intent = "qa"
    return {"intent": intent}

def retrieve_context(state: AgentState):
    context, sources = retrieve(state["question"], k=8)
    return {"context": context, "sources": sources}

def qa_agent(state: AgentState):
    answer = call_llm(
        "You are ResearchMate, a careful research-paper question answering assistant. "
        "Answer only from the supplied paper context. If the context is insufficient, "
        "say so clearly. Do not invent paper facts.",
        f"Question:\n{state['question']}\n\nPaper context:\n{state.get('context','')}",
    )
    return {"answer": answer}

def summary_agent(state: AgentState):
    answer = call_llm(
        "You summarize research papers faithfully. Use only the supplied paper context. "
        "Return a clear structured summary with: problem, objective, methodology, "
        "dataset/experimental setup, results, limitations, and conclusion. "
        "If a section is unavailable, say 'Not stated in the retrieved text'.",
        f"Request:\n{state['question']}\n\nPaper context:\n{state.get('context','')}",
    )
    return {"answer": answer}

def compare_agent(state: AgentState):
    answer = call_llm(
        "You are a research comparison assistant. Compare papers using only supplied "
        "evidence. Clearly separate Paper A, Paper B, etc. Use a compact table when useful. "
        "Do not invent missing metrics.",
        f"Request:\n{state['question']}\n\nRetrieved paper context:\n{state.get('context','')}",
    )
    return {"answer": answer}

def gap_agent(state: AgentState):
    answer = call_llm(
        "You are a literature-review assistant. Identify possible research gaps only from "
        "limitations, differences, missing evaluations, and future-work statements in the "
        "provided paper context. Label conclusions as 'possible research gap' rather than "
        "claiming they are universally established.",
        f"Request:\n{state['question']}\n\nRetrieved paper context:\n{state.get('context','')}",
    )
    return {"answer": answer}

def quiz_agent(state: AgentState):
    answer = call_llm(
        "Create a short 5-question multiple-choice quiz from the supplied research-paper "
        "context. Include A-D choices, correct answer, and a one-sentence explanation. "
        "Do not use facts not present in the context.",
        f"Request:\n{state['question']}\n\nPaper context:\n{state.get('context','')}",
    )
    return {"answer": answer}

def route_after_intent(state: AgentState):
    return state["intent"]

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("analyze_intent", analyze_intent)
    graph.add_node("retrieve_context", retrieve_context)
    graph.add_node("qa", qa_agent)
    graph.add_node("summary", summary_agent)
    graph.add_node("compare", compare_agent)
    graph.add_node("gap", gap_agent)
    graph.add_node("quiz", quiz_agent)

    graph.add_edge(START, "analyze_intent")
    graph.add_edge("analyze_intent", "retrieve_context")

    graph.add_conditional_edges(
        "retrieve_context",
        route_after_intent,
        {
            "qa": "qa",
            "summary": "summary",
            "compare": "compare",
            "gap": "gap",
            "quiz": "quiz",
        },
    )

    for node in ["qa", "summary", "compare", "gap", "quiz"]:
        graph.add_edge(node, END)

    return graph.compile()

GRAPH = build_graph()

def run_agent(question: str):
    result = GRAPH.invoke({"question": question})
    return {
        "answer": result.get("answer", ""),
        "intent": result.get("intent", "qa"),
        "sources": result.get("sources", []),
    }
