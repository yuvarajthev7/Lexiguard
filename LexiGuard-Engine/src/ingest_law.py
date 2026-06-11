import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# STAGE 1: READ THE PDF
# This function opens the PDF file and extracts all its text.
def load_pdf(file_path):
    # We use PyPDFLoader to read the raw file content.
    loader = PyPDFLoader(file_path)
    documents = loader.load()
    return documents

# STAGE 2: SLICE THE TEXT (CHUNKING)
# We break the long law text into smaller pieces called "chunks."
def split_legal_text(documents):
    # We use a recursive splitter to keep related information together.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,      # Maximum size of each text slice.
        chunk_overlap=200,    # Repeated text to keep context between slices.
        # We try to split at "Section" or "Article" headers so legal rules stay whole.
        separators=["\nSection", "\nArticle", "\n\n", ". "]
    )
    chunks = text_splitter.split_documents(documents)
    return chunks

# STAGE 3: RUN THE PROCESS
if __name__ == "__main__":
    # Path to the folder containing your raw PDF files.
    DATA_FOLDER = "../data_raw"

    # Use glob to find every PDF file in that folder automatically.
    pdf_files = glob.glob(os.path.join(DATA_FOLDER, "*.pdf"))

    if not pdf_files:
        print(f"No PDFs found in {DATA_FOLDER}")
    else:
        # Loop through each PDF found and process it.
        for file_path in pdf_files:
            print(f"\n--- Processing: {os.path.basename(file_path)} ---")

            # Step 1: Extract text from the PDF.
            docs = load_pdf(file_path)

            # Step 2: Break that text into legal chunks.
            chunks = split_legal_text(docs)

            print(f"Created {len(chunks)} legal chunks for this document.")
