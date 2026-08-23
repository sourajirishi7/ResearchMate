from typing import TypedDict, List, Dict, Any

class AgentState(TypedDict, total=False):
    question: str
    intent: str
    answer: str
    context: str
    sources: List[Dict[str, Any]]
    filenames: List[str]
