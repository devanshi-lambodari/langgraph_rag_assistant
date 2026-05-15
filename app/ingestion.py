import os
from dotenv import load_dotenv

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma

from langchain_community.embeddings import HuggingFaceEmbeddings

# LOAD ENV VARIABLES
load_dotenv()

# PATH TO DOCUMENTS
DOCS_PATH = "docs"

# STORE ALL DOCUMENTS
documents = []

# LOAD TXT FILES
for file in os.listdir(DOCS_PATH):

    if file.endswith(".txt"):

        file_path = os.path.join(DOCS_PATH, file)

        loader = TextLoader(file_path)

        documents.extend(loader.load())

print(f"Loaded {len(documents)} documents")


# SPLIT DOCUMENTS INTO CHUNKS
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")


# CREATE EMBEDDING MODEL
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# STORE IN CHROMADB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db"
)

print("Vector database created successfully!")