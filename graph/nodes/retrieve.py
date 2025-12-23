from typing import Any, Dict

from graph.state import GraphState
from ingestion import retriever

#for retrieveing docs from vector store - chroma
def retrieve(state: GraphState) -> Dict[str, Any]:
    print("---RETRIEVE---")
    question = state["question"]

    documents = retriever.invoke(question)
    return {"documents": documents, "question": question}
