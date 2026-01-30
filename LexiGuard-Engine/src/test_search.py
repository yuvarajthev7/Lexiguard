from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

DB_PATH = "../vector_db"

def test_retrieval():
    print("Loading Vector DB...")
    embedding_function = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_function)

    # Ask a question contained in the PDF
    query = "What is the penalty for data breach?"
    print(f"\nQuery: {query}")

    results = db.similarity_search(query, k=3)

    print("\n--- Top Result ---")
    if results:
        print(results[0].page_content)
    else:
        print("No results found.")

if __name__ == "__main__":
    test_retrieval()
