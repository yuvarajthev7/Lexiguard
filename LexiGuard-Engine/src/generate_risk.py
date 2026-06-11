import os
import requests
import torch
import gc
import pickle

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from flashrank import Ranker, RerankRequest
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# CONFIG
MODEL_DIR = "models"
DB_PATH = "vector_db"
BM25_PATH = "bm25.pkl"
NLI_PATH = os.path.join(MODEL_DIR, "nli-distilroberta-base")
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

# FORCE OFFLINE
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"


# ---------- BM25 ----------
def load_bm25():
    if not os.path.exists(BM25_PATH):
        raise RuntimeError("BM25 not found. Rebuild DB first.")
    with open(BM25_PATH, "rb") as f:
        return pickle.load(f)


# ---------- INTENT → ACT MAPPING ----------
def detect_target_act(query):
    q = query.lower()

    if "dpdp" in q or "data fiduciary" in q or "personal data" in q:
        return "Dpdp"
    if "director" in q or "board" in q or "company" in q:
        return "Companies"
    if "wages" in q:
        return "Wages"
    if "sexual harassment" in q or "posh" in q:
        return "Posh"
    if "sebi" in q:
        return "Sebi"
    if "constitution" in q:
        return "Constitution"

    return None


# ---------- PIPELINE ----------
def run_pipeline(query):
    print("\n--- 1. Retrieval (TRUE HYBRID) ---")

    embedding_function = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={
            'device': 'cpu',
            'local_files_only': True
        },
        encode_kwargs={'normalize_embeddings': True}
    )

    db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_function)

    # Dense retrieval
    dense_docs = db.similarity_search(query, k=60)

    # BM25
    bm25 = load_bm25()
    sparse_docs = bm25.invoke(query)

    # Merge + dedupe
    combined = list({doc.page_content: doc for doc in dense_docs + sparse_docs}.values())

    print(f"Docs retrieved: {len(combined)}")

    # Remove junk
    combined = [doc for doc in combined if len(doc.page_content.strip()) > 120]

    # ---------- SOURCE FILTER ----------
    target_act = detect_target_act(query)

    if target_act:
        filtered = [
            doc for doc in combined
            if target_act.lower() in doc.metadata.get("source_act", "").lower()
        ]

        # fallback if filtering too aggressive
        if len(filtered) >= 5:
            combined = filtered
        else:
            print("⚠️ Weak filter fallback triggered")

    print(f"Docs after filtering: {len(combined)}")

    # ---------- RERANK ----------
    print("\n--- 2. Reranking ---")

    ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="models")

    passages = [{"id": i, "text": doc.page_content, "meta": doc.metadata}
                for i, doc in enumerate(combined)]

    reranked = ranker.rerank(RerankRequest(query=query, passages=passages))

    top_docs = reranked[:8]
    context = "\n\n".join([d['text'] for d in top_docs])

    top_source = top_docs[0]['meta'].get("source_act", "Unknown") if top_docs else "Unknown"

    # ---------- REASONING ----------
    print("\n--- 3. Reasoning ---")

    prompt = f"""
You are a strict Legal Auditor.

Use ONLY the provided context.
Do NOT guess or assume.
Do NOT use outside knowledge.

If the exact legal provision is present → answer clearly.
If partially present → explain cautiously.
If absent → say:
"The provided statutory text does not contain information regarding this query."

Context:
{context}

Query: {query}

Format:

### Legal Analysis
...

### Compliance Verdict
...

### Citations
...
"""

    response = requests.post(OLLAMA_URL, json={
        "model": "llama3",
        "prompt": prompt,
        "temperature": 0.0,
        "stream": False
    })

    final = response.json()["response"]

    # ---------- NLI ----------
    print("\n--- 4. NLI Verification ---")

    tokenizer = AutoTokenizer.from_pretrained(NLI_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_PATH)

    inputs = tokenizer(context, final, return_tensors="pt", truncation=True, max_length=512)

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=1).squeeze()
    entailment = probs[2].item()
    neutral = probs[1].item()

    if "does not contain information" in final.lower():
        confidence = 75.0
    else:
        confidence = round((entailment + 0.5 * neutral) * 100, 2)

    # ---------- WRONG LAW PENALTY ----------
    if target_act and target_act.lower() not in final.lower():
        confidence = min(confidence, 60.0)

    verdict = "Grey Area"
    if "Non-Compliant" in final:
        verdict = "Non-Compliant"
    elif "Compliant" in final:
        verdict = "Compliant"

    del model
    gc.collect()

    return final, confidence, verdict, top_source


# ---------- MAIN ----------
if __name__ == "__main__":
    q = input("\nEnter query: ")
    ans, conf, verd, src = run_pipeline(q)

    print("\n" + "="*50)
    print("LEXIGUARD REPORT")
    print("="*50)
    print(ans)
    print("-"*50)
    print(f"VERDICT: {verd} | CONFIDENCE: {conf}% | SOURCE: {src}")
