from dotenv import load_dotenv

from langgraph.graph import StateGraph, END

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_groq import ChatGroq

from app.state import GraphState

load_dotenv()

# -----------------------------
# LOAD EMBEDDING MODEL
# -----------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------
# LOAD VECTOR DATABASE
# -----------------------------

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

# -----------------------------
# LOAD LLM
# -----------------------------

llm = ChatGroq(
    model_name="llama-3.3-70b-versatile"
)

# -----------------------------
# NODE 1: RETRIEVAL
# -----------------------------

def retrieve(state: GraphState):

    print("\n--- RETRIEVING DOCUMENTS ---")

    question = state["question"]

    results = vectorstore.similarity_search(question, k=3)

    docs = [doc.page_content for doc in results]

    return {
        "retrieved_docs": docs
    }

# -----------------------------
# NODE 2: DOCUMENT GRADING
# -----------------------------

def grade_documents(state: GraphState):

    print("\n--- GRADING DOCUMENTS ---")

    question = state["question"]

    docs = state["retrieved_docs"]

    filtered_docs = []

    for doc in docs:

        prompt = f"""
        Question:
        {question}

        Document:
        {doc}

        Is this document relevant to the question?

        Answer ONLY:
        yes
        or
        no
        """

        response = llm.invoke(prompt)

        answer = response.content.strip().lower()

        if "yes" in answer:
            filtered_docs.append(doc)

    return {
        "filtered_docs": filtered_docs
    }

# -----------------------------
# CONDITIONAL EDGE
# -----------------------------

def decide_to_generate(state: GraphState):

    print("\n--- DECIDING NEXT STEP ---")

    filtered_docs = state["filtered_docs"]

    if len(filtered_docs) == 0:

        print("No relevant documents found.")

        return "rewrite"

    else:

        print("Relevant documents found.")

        return "generate"

# -----------------------------
# NODE 3: QUERY REWRITE
# -----------------------------

def rewrite_query(state: GraphState):

    print("\n--- REWRITING QUERY ---")

    question = state["question"]

    retry_count = state.get("retry_count", 0)

    prompt = f"""
    Rewrite this technical question
    to improve document retrieval:

    {question}
    """

    response = llm.invoke(prompt)

    rewritten_question = response.content

    return {
        "question": rewritten_question,
        "retry_count": retry_count + 1
    }

# -----------------------------
# NODE 4: GENERATION
# -----------------------------

def generate_answer(state: GraphState):

    print("\n--- GENERATING ANSWER ---")

    question = state["question"]

    docs = state["filtered_docs"]

    context = "\n\n".join(docs)

    prompt = f"""
    Answer the question using ONLY
    the provided context.

    Context:
    {context}

    Question:
    {question}
    """

    response = llm.invoke(prompt)

    return {
        "generation": response.content
    }

# -----------------------------
# BUILD GRAPH
# -----------------------------

workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve)

workflow.add_node("grade_documents", grade_documents)

workflow.add_node("rewrite", rewrite_query)

workflow.add_node("generate", generate_answer)

# -----------------------------
# ADD EDGES
# -----------------------------

workflow.set_entry_point("retrieve")

workflow.add_edge("retrieve", "grade_documents")

workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "rewrite": "rewrite",
        "generate": "generate"
    }
)

workflow.add_edge("rewrite", "retrieve")

workflow.add_edge("generate", END)

# -----------------------------
# COMPILE GRAPH
# -----------------------------

app = workflow.compile()

# -----------------------------
# RUN GRAPH
# -----------------------------
