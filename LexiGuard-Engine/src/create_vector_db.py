import os
import shutil
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- CONFIGURATION ---
# Use the LOCAL path for the model you downloaded previously
LOCAL_MODEL_PATH = "../models/all-MiniLM-L6-v2"
DB_PATH = "../vector_db"

# Force Offline Mode for HuggingFace
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'

def create_db():
    # Define document hierarchy (Rank 1 = Highest Authority)
    sources = [
        {"path": "../data_raw/constitution_india.pdf", "type": "Statute", "rank": 1},
        {"path": "../data_raw/a2023-22.pdf", "type": "Statute", "rank": 2},
        {"path": "../data_raw/Company-Policy-and-Procedure-June-1.18-V6.0.pdf", "type": "Internal Policy", "rank": 3}
    ]

    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\nSection", "\nArticle", "\nCHAPTER", "\n\n", ". "]
    )

    for source in sources:
        if not os.path.exists(source["path"]):
            print(f"Warning: File not found at {source['path']}")
            continue

        print(f"Processing {source['type']} (Rank {source['rank']}): {source['path']}")
        loader = PyPDFLoader(source['path'])
        docs = loader.load()

        # Inject metadata for Hierarchical Ranking
        for doc in docs:
            doc.metadata["doc_type"] = source["type"]
            doc.metadata["rank"] = source["rank"]

        chunks = text_splitter.split_documents(docs)
        all_chunks.extend(chunks)

    # Initialize Local Embeddings
    print("Initializing offline embedding model...")
    embedding_function = HuggingFaceEmbeddings(model_name=LOCAL_MODEL_PATH)

    # Clear and Create Vector DB
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

    print(f"Generating local Vector DB with {len(all_chunks)} chunks...")
    db = Chroma.from_documents(
        documents=all_chunks,
        embedding=embedding_function,
        persist_directory=DB_PATH
    )
    print(f"SUCCESS: Sovereign Vector DB saved to {DB_PATH}")

if __name__ == "__main__":
    create_db()
