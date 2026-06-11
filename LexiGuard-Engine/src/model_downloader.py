from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# This pulls the embedding model (Stage 1)
print("Downloading Embedding Model...")
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# This pulls the NLI Guardrail model (Stage 4)
print("Downloading NLI Model...")
AutoTokenizer.from_pretrained("cross-encoder/nli-distilroberta-base")
AutoModelForSequenceClassification.from_pretrained("cross-encoder/nli-distilroberta-base")

print("SUCCESS: Models are now localized!")
