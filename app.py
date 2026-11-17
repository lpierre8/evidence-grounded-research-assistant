from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from egra.documents import parse_document
from egra.ollama import OllamaClient, OllamaError
from egra.qa import answer_question
from egra.retrieval import HybridRetriever


st.set_page_config(page_title="Evidence-Grounded Research Assistant", page_icon="🔎", layout="wide")
st.title("Evidence-Grounded Research Assistant")
st.caption("Ask questions about local documents and inspect the evidence behind each answer.")

with st.sidebar:
    st.header("Settings")
    generation_model = st.text_input("Answer model", "qwen3:4b-instruct")
    embedding_model = st.text_input("Embedding model", "nomic-embed-text")
    top_k = st.slider("Retrieved passages", 3, 8, 5)
    st.info("Documents are processed locally. Generated citations show support, not whether a source is true.")

uploads = st.file_uploader(
    "Upload research documents",
    type=["pdf", "txt", "md"],
    accept_multiple_files=True,
)

if uploads and st.button("Index documents", type="primary"):
    client = OllamaClient()
    chunks = []
    try:
        with st.spinner("Parsing and indexing documents..."):
            with tempfile.TemporaryDirectory() as temp_dir:
                for upload in uploads:
                    path = Path(temp_dir) / upload.name
                    path.write_bytes(upload.getvalue())
                    chunks.extend(parse_document(path))
            st.session_state.retriever = HybridRetriever(chunks, client, embedding_model)
            st.session_state.client = client
            st.session_state.document_names = [upload.name for upload in uploads]
        st.success(f"Indexed {len(chunks)} passages from {len(uploads)} document(s).")
    except (OllamaError, ValueError) as exc:
        st.error(str(exc))

if "retriever" in st.session_state:
    st.success("Ready: " + ", ".join(st.session_state.document_names))
    question = st.text_area("Question", placeholder="What evidence do the documents provide about ...?")
    if st.button("Answer", disabled=not question.strip()):
        try:
            with st.spinner("Retrieving evidence and checking claims..."):
                sources = st.session_state.retriever.search(question, top_k=top_k)
                result = answer_question(question, sources, st.session_state.client, generation_model)
            st.subheader("Answer")
            if result.refused:
                st.warning(result.text)
            else:
                st.write(result.text)
            if result.warning:
                st.caption(result.warning)

            with st.expander("Claim verification", expanded=True):
                for claim in result.claims:
                    icon = "✅" if claim.supported else "❌"
                    st.markdown(f"{icon} **{claim.text}**")
                    st.caption(claim.explanation)

            st.subheader("Retrieved evidence")
            for source in result.sources:
                with st.expander(
                    f"[{source.chunk_id}] {source.document}, page {source.page} · score {source.score:.2f}"
                ):
                    st.write(source.text)
        except (OllamaError, ValueError) as exc:
            st.error(str(exc))
else:
    st.info("Upload and index at least one document to begin.")

