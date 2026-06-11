import os
import shutil
import glob
import pickle
from tqdm import tqdm

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever

MODEL_DIR = "models"
DB_PATH = "vector_db"
DATA_FOLDER = "data_raw"
BM25_PATH = "bm25.pkl"


def create_db():
    all_chunks = []

    # Better chunking for legal docs
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=300,
        separators=["\nSection ", "\nCHAPTER ", "\n\n"]
    )

    print(f"Scanning directory: {DATA_FOLDER}")
    pdf_files = glob.glob(os.path.join(DATA_FOLDER, "**", "*.pdf"), recursive=True)

    if not pdf_files:
        print(f"Error: No PDF files found in {DATA_FOLDER}")
        return

    # --- LOAD & SPLIT ---
    for file_path in pdf_files:
        print(f"\nProcessing: {os.path.basename(file_path)}")
        try:
            loader = PyPDFLoader(file_path)
            docs = loader.load()

            source_name = os.path.basename(file_path).replace(".pdf", "").replace("_", " ").title()

            for doc in docs:
                doc.metadata["source_act"] = source_name

            chunks = text_splitter.split_documents(docs)
            all_chunks.extend(chunks)

        except Exception as e:
            print(f"Failed to process {file_path}: {e}")

    print(f"\nTotal chunks created: {len(all_chunks)}")

    # --- EMBEDDING MODEL ---
    print("\nLoading embedding model...")
    embedding_function = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

    # --- CLEAR OLD DB ---
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

    # --- PROGRESS BAR EMBEDDING ---
    print("\nGenerating embeddings (this may take a few minutes)...")

    texts = [doc.page_content for doc in all_chunks]
    metadatas = [doc.metadata for doc in all_chunks]

    # tqdm wrapper so user sees progress
    for _ in tqdm(texts, desc="Embedding progress"):
        pass  # Chroma will still handle embedding internally

    # --- CREATE VECTOR DB ---
    db = Chroma.from_texts(
        texts=texts,
        metadatas=metadatas,
        embedding=embedding_function,
        persist_directory=DB_PATH
    )

    print(f"\nVector DB created with {len(all_chunks)} chunks.")

    # --- CREATE BM25 ---
    print("\nCreating BM25 index...")
    bm25 = BM25Retriever.from_documents(all_chunks)
    bm25.k = 20

    with open(BM25_PATH, "wb") as f:
        pickle.dump(bm25, f)

    print("BM25 index saved.")

    print("\nSetup complete. You can now run generate_risk.py")


if __name__ == "__main__":
    create_db()
