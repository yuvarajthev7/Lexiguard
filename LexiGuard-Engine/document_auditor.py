import os
import pandas as pd
from tqdm import tqdm
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import your bulletproof engine
from src.generate_risk import run_lexiguard_pipeline

def autonomous_document_audit(pdf_path, output_csv="audit_report.csv"):
    print(f"\n📄 Starting Autonomous Audit on: {pdf_path}")

    if not os.path.exists(pdf_path):
        print(f"❌ Error: Could not find {pdf_path}")
        return

    # 1. Load and Slice the Target Document (The Company Policy)
    print("✂️ Slicing document into individual clauses...")
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # We cut the policy into small, readable chunks (approx 1 paragraph each)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=50)
    policy_clauses = text_splitter.split_documents(docs)

    print(f"🔍 Found {len(policy_clauses)} clauses to analyze. Starting the engine...")

    audit_findings = []

    # 2. Loop through every single clause
    for i, clause in enumerate(tqdm(policy_clauses, desc="Auditing Clauses")):
        clause_text = clause.page_content.strip()

        if len(clause_text) < 50:
            continue # Skip tiny fragments like page numbers

        # 3. Create a specialized prompt for the engine
        audit_prompt = f"Analyze this specific company policy clause for compliance risks against Indian Law: '{clause_text}'"

        try:
            # 4. Feed it to LexiGuard
            response, confidence, verdict, source = run_lexiguard_pipeline(audit_prompt)

            # 5. ONLY save it if the AI finds a problem (Ignore perfectly legal clauses to save reading time)
            if verdict in ["Non-Compliant", "Grey Area"]:
                audit_findings.append({
                    "Clause_Preview": clause_text[:150] + "...",
                    "Full_Clause_Text": clause_text,
                    "Risk_Level": verdict,
                    "AI_Analysis": response,
                    "Law_Cited": source,
                    "Confidence_%": confidence
                })

        except Exception as e:
            print(f"\n⚠️ Error on clause {i}: {str(e)}")

    # 6. Generate the Redlined Report
    if len(audit_findings) > 0:
        df = pd.DataFrame(audit_findings)
        df.to_csv(output_csv, index=False)
        print(f"\n🚨 AUDIT COMPLETE: Found {len(audit_findings)} potential compliance violations!")
        print(f"📄 Full redlined report saved to: {output_csv}")
    else:
        print("\n✅ AUDIT COMPLETE: The document appears fully compliant with no major risks found!")

if __name__ == "__main__":
    # Test it out! Just point it to any draft policy PDF you have
    target_pdf = input("Enter the path to the PDF you want to audit (e.g., data_raw/company_policy.pdf): ")
    autonomous_document_audit(target_pdf)
