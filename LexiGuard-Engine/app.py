import streamlit as st
import time
import os
import pandas as pd
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Import your bulletproof backend pipeline
from src.generate_risk import run_lexiguard_pipeline

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="LexiGuard | Sovereign Legal AI",
    page_icon="⚖️",
    layout="wide"
)

# Custom CSS for that sharp corporate look
st.markdown("""
    <style>
    .stButton>button { width: 100%; border-radius: 5px; font-weight: bold; background-color: #1E1E1E; color: white; }
    .verdict-compliant { color: #28a745; font-weight: bold; font-size: 28px; }
    .verdict-non-compliant { color: #dc3545; font-weight: bold; font-size: 28px; }
    .verdict-grey { color: #ffc107; font-weight: bold; font-size: 28px; }
    .metric-label { font-size: 14px; color: #888; margin-bottom: -10px;}
    </style>
""", unsafe_allow_html=True)

# --- HEADER ---
st.title("⚖️ LexiGuard Corporate Dashboard")
st.markdown("**Offline AI/ML Legal Audit Engine** | *Powered by Llama-3 & Hybrid RAG*")
st.markdown("---")

# --- WORKSPACE TABS ---
# This creates two clickable tabs at the top of your app!
tab1, tab2 = st.tabs(["💬 Single Query Audit", "📄 Autonomous Document Audit"])


# ==========================================
# TAB 1: SINGLE QUERY CHAT
# ==========================================
with tab1:
    st.header("Single Action Audit")
    query = st.text_area(
        "Enter a proposed business action or compliance query:",
        height=150,
        placeholder="e.g., Does the Code on Wages prohibit discrimination on the ground of sex in matters of recruitment?"
    )

    if st.button("Run Compliance Audit 🚀", key="chat_btn"):
        if not query.strip():
            st.warning("Please enter a query first!")
        else:
            with st.spinner("LexiGuard is analyzing statutes..."):
                start_time = time.time()
                try:
                    response, confidence, verdict, source = run_lexiguard_pipeline(query)
                    latency = round(time.time() - start_time, 2)

                    # Results Dashboard
                    st.markdown("---")
                    col1, col2, col3, col4 = st.columns(4)

                    verdict_color = "verdict-grey"
                    if verdict == "Compliant": verdict_color = "verdict-compliant"
                    elif verdict == "Non-Compliant": verdict_color = "verdict-non-compliant"

                    with col1:
                        st.markdown("<div class='metric-label'>Final Verdict</div>", unsafe_allow_html=True)
                        st.markdown(f"<span class='{verdict_color}'>{verdict}</span>", unsafe_allow_html=True)
                    with col2: st.metric("Guardrail Confidence", f"{confidence}%")
                    with col3: st.metric("Primary Citation", source)
                    with col4: st.metric("Processing Latency", f"{latency} s")

                    st.markdown("---")
                    st.subheader("Detailed Legal Analysis")
                    st.info(response)

                except Exception as e:
                    st.error(f"Engine Error: {str(e)}")


# ==========================================
# TAB 2: AUTONOMOUS DOCUMENT AUDITOR (DRAG & DROP)
# ==========================================
with tab2:
    st.header("Autonomous Contract & Policy Auditor")
    st.markdown("Drag and drop a draft policy or contract. LexiGuard will read it line-by-line and flag any compliance violations.")

    # The Drag and Drop Widget
    uploaded_file = st.file_uploader("Upload a PDF Document", type=["pdf"])

    if uploaded_file is not None:
        if st.button("Start Autonomous Audit 🕵️‍♂️", key="doc_btn"):

            # Step 1: Save the uploaded file temporarily so PyPDFLoader can read it
            temp_pdf_path = "temp_uploaded_audit.pdf"
            with open(temp_pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            st.info("📄 File accepted! Slicing document into clauses...")

            try:
                # Step 2: Slice the Document
                loader = PyPDFLoader(temp_pdf_path)
                docs = loader.load()
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=50)
                policy_clauses = text_splitter.split_documents(docs)

                # Filter out tiny fragments
                valid_clauses = [c.page_content.strip() for c in policy_clauses if len(c.page_content.strip()) >= 50]

                st.success(f"✂️ Document successfully sliced into {len(valid_clauses)} readable clauses.")

                # Step 3: Setup the UI Progress Bar
                progress_bar = st.progress(0)
                status_text = st.empty()

                audit_findings = []

                # Step 4: Map-Reduce Loop (The AI working through the doc)
                for i, clause_text in enumerate(valid_clauses):
                    # Update UI so user knows it hasn't frozen
                    status_text.text(f"Auditing Clause {i + 1} of {len(valid_clauses)}...")
                    progress_bar.progress((i + 1) / len(valid_clauses))

                    audit_prompt = f"Analyze this specific company policy clause for compliance risks against Indian Law: '{clause_text}'"

                    # Feed it to the engine
                    response, confidence, verdict, source = run_lexiguard_pipeline(audit_prompt)

                    # Only record it if it breaks the law or is suspicious
                    if verdict in ["Non-Compliant", "Grey Area"]:
                        audit_findings.append({
                            "Risk Level": verdict,
                            "Problematic Clause": clause_text,
                            "Law Violated/Cited": source,
                            "AI Analysis": response,
                            "Confidence": f"{confidence}%"
                        })

                # Step 5: Display the Final Report
                st.markdown("---")
                if len(audit_findings) > 0:
                    st.error(f"🚨 AUDIT COMPLETE: Found {len(audit_findings)} potential compliance violations!")

                    # Convert to pandas dataframe for a beautiful table
                    df_report = pd.DataFrame(audit_findings)
                    st.dataframe(df_report, use_container_width=True)

                    # Add a button to let them download the report as a CSV
                    csv = df_report.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Redlined Report (CSV)",
                        data=csv,
                        file_name='lexiguard_audit_report.csv',
                        mime='text/csv',
                    )
                else:
                    st.success("✅ AUDIT COMPLETE: The document appears fully compliant! No major risks found.")

            except Exception as e:
                st.error(f"Document Processing Error: {str(e)}")

            finally:
                # Clean up the temporary file so we don't clutter your hard drive
                if os.path.exists(temp_pdf_path):
                    os.remove(temp_pdf_path)
