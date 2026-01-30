import os
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA
from pydantic import ConfigDict, Field, SkipValidation
from langchain_community.retrievers import BM25Retriever
from langchain_community.document_compressors import FlashrankRerank
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

# --- CONFIGURATION ---
LOCAL_MODEL_PATH = "../models/all-MiniLM-L6-v2"
# Note: For fully offline, download 'cross-encoder/nli-distilroberta-base' to this path
NLI_MODEL_PATH = "cross-encoder/nli-distilroberta-base"
DB_PATH = "../vector_db"
MODEL_NAME = "llama3"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# --- FEATURE 3: NLI GUARDRAIL CLASS ---
class LexiGuardValidator:
    def __init__(self, model_name=NLI_MODEL_PATH):
        print(f"--- Loading NLI Guardrail Model ({model_name}) ---")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.labels = ['contradiction', 'neutral', 'entailment']

    def validate(self, context: str, response: str):
        # We check the entailment between the retrieved source and LLM response
        inputs = self.tokenizer(context, response, return_tensors='pt', truncation=True, max_length=512)
        with torch.no_grad():
            outputs = self.model(**inputs)
            scores = torch.softmax(outputs.logits, dim=1).tolist()[0]

        label = self.labels[scores.index(max(scores))]
        confidence = max(scores)
        return label, confidence

# --- MANUAL HYBRID RETRIEVER ---
class HybridRetriever(BaseRetriever):
    bm25: SkipValidation[BM25Retriever] = Field(description="Keyword retriever")
    vector: SkipValidation[any] = Field(description="Vector retriever")
    k: int = 10

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        bm25_docs = self.bm25.invoke(query)
        vector_docs = self.vector.invoke(query)
        seen = set()
        combined = []
        for doc in bm25_docs + vector_docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                combined.append(doc)
        return combined[: self.k]

def flashrank_rerank(query: str, docs: List[Document], top_k: int = 5):
    compressor = FlashrankRerank()
    reranked = compressor.compress_documents(documents=docs, query=query)
    return reranked[:top_k]

def run_hybrid_audit(user_query):
    print("--- 1. Initializing Hybrid Engines (Dense + Sparse) ---")
    embedding_function = HuggingFaceEmbeddings(model_name=LOCAL_MODEL_PATH)
    db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_function)
    vector_retriever = db.as_retriever(search_kwargs={"k": 10})

    all_docs = db.get()
    langchain_docs = [Document(page_content=text, metadata=meta) for text, meta in zip(all_docs["documents"], all_docs["metadatas"])]
    bm25_retriever = BM25Retriever.from_documents(langchain_docs)

    hybrid_retriever = HybridRetriever(bm25=bm25_retriever, vector=vector_retriever, k=15)

    print("--- 2. Applying FlashRank Reranking (CPU-Optimized) ---")
    retrieved_docs = hybrid_retriever.invoke(user_query)
    reranked_docs = flashrank_rerank(user_query, retrieved_docs, top_k=5)

    # Combine context for NLI validation later
    full_source_text = "\n".join([doc.page_content for doc in reranked_docs])

    llm = OllamaLLM(model=MODEL_NAME)
    template = """
    SYSTEM: You are the LexiGuard Compliance Auditor.
    Use the following RERANKED legal context to answer.
    CONTEXT: {context}
    QUERY: {question}
    OUTPUT:
    ### SITUATIONAL ANALYSIS
    ### COMPLIANCE RISK: [SCORE 0-100]
    ### RECOMMENDED ACTION
    """
    prompt = PromptTemplate(template=template, input_variables=["context", "question"])

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm, chain_type="stuff", retriever=db.as_retriever(),
        return_source_documents=True, chain_type_kwargs={"prompt": prompt}
    )

    print("--- 3. Running Final Reasoning ---")
    response = qa_chain.invoke({"query": user_query, "input_documents": reranked_docs})
    answer = response["result"]

    # --- GUARDRAIL STEP ---
    validator = LexiGuardValidator()
    status, conf = validator.validate(full_source_text, answer)

    print("\n" + "=" * 50)
    print("      LEXIGUARD HYBRID AUDIT REPORT      ")
    print("=" * 50 + "\n")
    print(answer)

    print("\n" + "-" * 50)
    print(f"VERIFICATION STATUS: {status.upper()} ({conf:.2%} Confidence)")
    if status == 'contradiction':
        print("--->Response contradicts retrieved legal text!")
    elif status == 'entailment':
        print("--->Logically consistent with statutory sources.")
    print("-" * 50)

if __name__ == "__main__":
    query = input("Enter query: ")
    run_hybrid_audit(query)
