import os
from dotenv import load_dotenv

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_groq import ChatGroq

# LOAD ENV VARIABLES
load_dotenv()

# LOAD EMBEDDING MODEL
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# LOAD VECTOR DATABASE
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

# LOAD GROQ MODEL
llm = ChatGroq(
    model_name="llama-3.3-70b-versatile"
)

# USER QUESTION
query = input("Ask a question: ")

# RETRIEVE RELEVANT DOCUMENTS
results = vectorstore.similarity_search(query, k=3)

# BUILD CONTEXT
context = "\n\n".join([doc.page_content for doc in results])

# CREATE PROMPT
prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}

Answer clearly and accurately.
"""

# GENERATE RESPONSE
response = llm.invoke(prompt)

# PRINT RESPONSE
print("\nAI Answer:\n")

print(response.content)