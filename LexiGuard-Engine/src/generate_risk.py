import os
import json
import requests
import torch
import gc
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from flashrank import Ranker, RerankRequest
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# --- CONFIGURATION ---
LOCAL_MODEL_PATH = "sentence-transformers/all-MiniLM-L6-v2"
DB_PATH = "vector_db"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
NLI_MODEL_NAME = "cross-encoder/nli-distilroberta-base"

# Ensure offline mode is disabled just for the initial model download
os.environ['TRANSFORMERS_OFFLINE'] = '0'
os.environ['HF_DATASETS_OFFLINE'] = '0'

def run_lexiguard_pipeline(query):
    print("\n--- 1. Initializing Hybrid Engines (Dense + Sparse) ---")

    # Load Embeddings and Database (Forced to CPU to prevent VRAM crash)
    try:
        embedding_function = HuggingFaceEmbeddings(
            model_name=LOCAL_MODEL_PATH,
            model_kwargs={'device': 'cpu'}
        )
        db = Chroma(persist_directory=DB_PATH, embedding_function=embedding_function)
    except Exception as e:
        raise RuntimeError(f"Database/Embedding Error: {str(e)}\nMake sure you are running from the root folder!")

    # Dense Search (Get top 15 broad matches)
    dense_docs = db.similarity_search(query, k=15)

    if not dense_docs:
        return "No relevant documents found.", 0.0, "Error", "None"

    # Sparse Search (BM25 Keyword matching on the dense results)
    bm25_retriever = BM25Retriever.from_documents(dense_docs)
    bm25_retriever.k = 10
    sparse_docs = bm25_retriever.invoke(query)

    # Combine and deduplicate documents
    combined_docs = {doc.page_content: doc for doc in dense_docs + sparse_docs}.values()

    print("--- 2. Applying FlashRank Reranking (CPU-Optimized) ---")
    ranker = Ranker(model_name="ms-marco-MultiBERT-L-12", cache_dir="models/flashrank_cache")

    # Format for FlashRank
    passages = [
        {"id": i, "text": doc.page_content, "meta": doc.metadata}
        for i, doc in enumerate(combined_docs)
    ]
    rerankrequest = RerankRequest(query=query, passages=passages)
    reranked_results = ranker.rerank(rerankrequest)

    # Extract Top 3 Reranked Documents
    top_3_docs = reranked_results[:3]
    context_text = "\n\n".join([doc['text'] for doc in top_3_docs])

    # Grab the top source cited for telemetry
    top_source = "Unknown Source"
    if len(top_3_docs) > 0 and 'meta' in top_3_docs[0] and 'source_act' in top_3_docs[0]['meta']:
        top_source = top_3_docs[0]['meta']['source_act']

    print("--- 3. Running Final Reasoning ---")

    # Strict Prompt Engineering for Llama 3
    system_prompt = f"""You are LexiGuard, an expert corporate legal AI.
    Analyze the query using ONLY the provided statutory context.
    Do not use outside knowledge.

    Context:
    {context_text}

    Query: {query}

    You MUST output your response exactly in this format:
    ### Legal Analysis
    [Explain the law clearly]

    ### Compliance Verdict
    [State if it is Compliant, Non-Compliant, or a Grey Area]

    ### Citations
    [List the specific sections and acts referenced]
    """

    payload = {
        "model": "llama3",
        "prompt": system_prompt,
        "stream": False,
        "temperature": 0.1 # Keep it strictly factual
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        final_response = response.json().get("response", "Error generating response.")
    except Exception as e:
        final_response = f"LLM Generation Error: Ensure Ollama is running. Details: {str(e)}"
        return final_response, 0.0, "Error", top_source

    print("--- 4. Loading NLI Guardrail Model ---")
    # Cross-Encoder Guardrail to prevent hallucinations
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
    # Force the guardrail to run on CPU
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME).to("cpu")

    # Compare the actual law (premise) to Llama's answer (hypothesis)
    inputs = tokenizer(context_text, final_response, return_tensors="pt", truncation=True, max_length=512)
    # Ensure inputs are specifically sent to CPU as well
    inputs = {k: v.to('cpu') for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=1).squeeze()

    # Assuming standard NLI labels: 0=Contradiction, 1=Neutral, 2=Entailment
    entailment_score = probs[2].item()
    neutral_score = probs[1].item()
    contradiction_score = probs[0].item()

    # Calculate Confidence %
    if entailment_score > contradiction_score and entailment_score > neutral_score:
        nli_confidence = round(entailment_score * 100, 2)
    elif neutral_score > contradiction_score:
        nli_confidence = round(neutral_score * 100, 2)
    else:
        nli_confidence = round((1 - contradiction_score) * 100, 2) # Inverse for contradiction

    # Extract Verdict String for the UI
    verdict = "Grey Area"
    if "### Compliance Verdict\nCompliant" in final_response or "### Compliance Verdict\n\nCompliant" in final_response:
        verdict = "Compliant"
    elif "### Compliance Verdict\nNon-Compliant" in final_response or "### Compliance Verdict\n\nNon-Compliant" in final_response:
        verdict = "Non-Compliant"

    # --- MEMORY CLEANUP ---
    # Clear the models from memory so the GPU/RAM doesn't crash on the next loop
    del model
    del tokenizer
    del embedding_function
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Return the 4 variables exactly as automatedtester.py expects them
    return final_response, nli_confidence, verdict, top_source

if __name__ == "__main__":
    test_query = input("Enter a legal query to test LexiGuard: ")
    ans, conf, verd, src = run_lexiguard_pipeline(test_query)
    print("\n==================================================")
    print("      LEXIGUARD HYBRID AUDIT REPORT      ")
    print("==================================================\n")
    print(ans)
    print("\n--------------------------------------------------")
    print(f"VERDICT: {verd.upper()} | GUARDRAIL CONFIDENCE: {conf}% | SOURCE: {src}")
    print("--------------------------------------------------")
