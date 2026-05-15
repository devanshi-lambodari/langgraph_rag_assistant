from typing import TypedDict, List

class GraphState(TypedDict):

    question: str

    rewritten_question: str

    retrieved_docs: List[str]

    filtered_docs: List[str]

    generation: str

    retry_count: int