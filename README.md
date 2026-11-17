# Evidence-Grounded Research Assistant

A local-first research assistant that answers questions about uploaded PDF and text documents. It combines BM25 and embedding retrieval, generates passage-level citations, checks each claim against its cited passage, and removes claims the verifier cannot support.

## MVP features

- Local PDF, TXT, and Markdown ingestion with page metadata
- Hybrid BM25 and semantic retrieval
- Local answer generation through Ollama
- Claim-level citation verification
- Evidence-based refusal for weak or unsupported answers
- Inspectable retrieved passages and verification explanations

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/) running locally
- Approximately 6 GB of free memory for the recommended models

Install the models:

```powershell
ollama pull qwen3:4b-instruct
ollama pull nomic-embed-text
```

Create an environment and install dependencies:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the application:

```powershell
streamlit run app.py
```

Upload one or more documents, select **Index documents**, enter a question, and inspect the answer, claim checks, and retrieved evidence.

## How it works

1. PyMuPDF extracts text while retaining document and page metadata.
2. The application creates overlapping passages of about 220 words.
3. BM25 and Ollama embeddings independently score passages. Their normalized scores are combined.
4. The local instruction model answers using only the retrieved passages and attaches source IDs to individual claims.
5. A second model call checks whether every claim follows directly from its cited evidence.
6. Unsupported claims are removed. If no claim survives, the assistant refuses to answer.

## Tests

```powershell
pytest
```

The unit tests cover document chunking, weak-evidence refusal, and removal of unsupported claims. The Ollama service is replaced with a deterministic fake in tests.

## Limitations and safety

- Citation support does not establish that the source itself is accurate.
- The verifier uses the same small model as generation and can make mistakes. The interface therefore exposes the source passage.
- PDF extraction quality depends on the document. Scanned PDFs require OCR, which is outside this MVP.
- Uploaded document text is treated as untrusted evidence rather than model instructions, but prompt-injection defenses are not perfect.
- The current index lives in memory and is rebuilt when the Streamlit session restarts.

## Project evaluation

The planned experiment compares this verified pipeline with the same retrieval and generation pipeline without claim checking. Evaluation will measure answer correctness, retrieval recall@5, citation support, citation completeness, unsupported-claim rate, refusal precision and recall, and response time.

