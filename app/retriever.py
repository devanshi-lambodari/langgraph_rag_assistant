from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# LOAD EMBEDDING MODEL
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# LOAD VECTOR DATABASE
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model
)

# USER QUESTION
query = input("Ask a question: ")

# SEARCH VECTOR DB
results = vectorstore.similarity_search(query, k=3)

print("\nTop Retrieved Documents:\n")

# PRINT RESULTS
for i, doc in enumerate(results, start=1):

    print(f"Result {i}")
    print(doc.page_content)
    print("-" * 50)