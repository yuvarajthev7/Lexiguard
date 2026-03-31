import os
import shutil
import glob
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- CONFIGURATION ---
# Pulling cleanly from HF to bypass the Arch/Git LFS corruption bug
LOCAL_MODEL_PATH = "sentence-transformers/all-MiniLM-L6-v2"

# Save directly to the root folder (Assuming you run this from LexiGuard-Engine root)
DB_PATH = "vector_db"
DATA_FOLDER = "data_raw"

def create_db():
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\nSection", "\nArticle", "\nCHAPTER", "\n\n", ". "]
    )

    # 1. Automatically find ALL PDFs inside data_raw (and any subfolders)
    print(f"Searching for laws in '{DATA_FOLDER}'...")
    pdf_files = glob.glob(os.path.join(DATA_FOLDER, "**", "*.pdf"), recursive=True)

    if not pdf_files:
        print(f"[ERROR] No PDFs found in {DATA_FOLDER}! Please drop your 5 laws in there.")
        return

    # 2. Process every PDF it finds
    for file_path in pdf_files:
        print(f"Processing: {file_path}")
        try:
            loader = PyPDFLoader(file_path)
            docs = loader.load()

            # Clean up the file name to use as the official Citation tag
            # e.g., "dpdp_act_2023.pdf" -> "Dpdp Act 2023"
            file_name = os.path.basename(file_path)
            clean_source_name = file_name.replace(".pdf", "").replace("_", " ").title()

            # Inject this metadata so LexiGuard knows exactly what law it is reading
            for doc in docs:
                doc.metadata["source_act"] = clean_source_name

            chunks = text_splitter.split_documents(docs)
            all_chunks.extend(chunks)

        except Exception as e:
            print(f"[ERROR] Failed to process {file_path}: {str(e)}")

    # 3. Initialize Embeddings
    print("\nInitializing embedding model...")
    embedding_function = HuggingFaceEmbeddings(model_name=LOCAL_MODEL_PATH)

    # 4. Clear old broken database and create the new one
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

    print(f"\nGenerating Sovereign Vector DB with {len(all_chunks)} total chunks...")
    db = Chroma.from_documents(
        documents=all_chunks,
        embedding=embedding_function,
        persist_directory=DB_PATH
    )
    print(f"✅ SUCCESS: Vector DB saved to {DB_PATH}")

if __name__ == "__main__":
    create_db()
