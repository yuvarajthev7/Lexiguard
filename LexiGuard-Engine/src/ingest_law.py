import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load the PDF
def load_pdf(file_path):
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents

# 2. The "Hierarchical" Logic (Simplified for Day 1)
# In standard RAG, you just split by characters.
# In LexiGuard, we try to keep "Sections" together.
def split_legal_text(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,      # Big enough for a legal section
        chunk_overlap=200,    # Context overlap
        separators=["\nSection", "\nArticle", "\n\n", ". "] # Prioritize splitting at Section headers
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

if __name__ == "__main__":
    file_path = "../data_raw/a2023-22.pdf" # Make sure you have this file
    print(f"Loading {file_path}...")
    docs = load_pdf(file_path)

    print(f"Splitting into legal chunks...")
    chunks = split_legal_text(docs)

    print(f"Created {len(chunks)} legal chunks.")
    # Preview a chunk to see if it cut off a Section mid-sentence
    print("--- Sample Chunk ---")
    print(chunks[5].page_content)
