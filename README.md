# Evidence-Grounded Research Assistant

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-5%20passing-2EA44F)](#tests)

A local-first research assistant that answers questions about uploaded research documents. It combines lexical and semantic retrieval, attaches passage-level citations, checks each generated claim against its cited evidence, and removes claims the verifier cannot support.

**Author:** Louis Pierre

**Repository:** https://github.com/lpierre8/evidence-grounded-research-assistant

## Why this project matters

General-purpose chat systems can produce fluent statements that are difficult to audit. This project makes document question answering inspectable: users can open the exact passages behind an answer and see whether each claim passed verification. Local execution also keeps uploaded documents and prompts on the user's computer.

## MVP features

- Local PDF, TXT, and Markdown ingestion with page metadata
- Hybrid BM25 and semantic retrieval
- Local answer generation through Ollama
- Claim-level citation verification
- Evidence-based refusal for weak or unsupported answers
- Inspectable retrieved passages and verification explanations
- Structured JSON output from the generation and verification stages
- No cloud API key or document upload to an external service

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

If PowerShell blocks environment activation, run the commands directly:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

## How it works

1. PyMuPDF extracts text while retaining document and page metadata.
2. The application creates overlapping passages of about 220 words.
3. BM25 and Ollama embeddings independently score passages. Their normalized scores are combined.
4. The local instruction model answers using only the retrieved passages and attaches source IDs to individual claims.
5. A second model call checks whether every claim follows directly from its cited evidence.
6. Unsupported claims are removed. If no claim survives, the assistant refuses to answer.

```text
PDF / TXT / Markdown
        |
        v
Text extraction and overlapping chunks
        |
        v
BM25 retrieval + Ollama embeddings
        |
        v
Qwen answer with passage IDs
        |
        v
Claim verifier
        |
        v
Supported answer + citations + visible evidence
```

## Technology choices

| Component | Choice | Reason |
| --- | --- | --- |
| Interface | Streamlit | Fast, inspectable local prototype |
| Generation | Qwen3 4B Instruct through Ollama | Local inference and structured output |
| Embeddings | nomic-embed-text | Local semantic retrieval |
| Lexical retrieval | BM25 | Strong exact-term matching |
| PDF parsing | PyMuPDF | Page-aware text extraction |
| Verification | Second constrained LLM call | Claim-by-claim support decisions |

## Tests

```powershell
pytest
```

The unit tests cover document chunking, weak-evidence refusal, supported-answer formatting, removal of unsupported claims, and score normalization. The Ollama service is replaced with a deterministic fake in tests.

Verified on the final submission build: **5 tests passed**.

## Data handling

- Uploaded files remain in Streamlit session memory and are not intentionally written to disk.
- Ollama processes embeddings and prompts locally at `localhost:11434`.
- The in-memory index disappears when the session restarts.
- The application accepts only PDF, TXT, and Markdown uploads.
- Source text is labeled as untrusted evidence so instructions embedded in documents do not override the system prompt.

## Limitations and safety

- Citation support does not establish that the source itself is accurate.
- The verifier uses the same small model as generation and can make mistakes. The interface therefore exposes the source passage.
- PDF extraction quality depends on the document. Scanned PDFs require OCR, which is outside this MVP.
- Uploaded document text is treated as untrusted evidence rather than model instructions, but prompt-injection defenses are not perfect.
- The current index lives in memory and is rebuilt when the Streamlit session restarts.

## Ethics and bias

The application can reproduce bias, errors, and omissions present in source documents or the local model. Citation verification checks whether a passage supports a claim; it does not prove that the passage is accurate, representative, or unbiased. Users should inspect the displayed evidence, compare important conclusions with primary sources, and avoid treating the tool as a substitute for professional medical, legal, or financial judgment. The system refuses weakly supported answers and exposes rejected claim checks to reduce overconfidence.

## Project evaluation

The planned experiment compares this verified pipeline with the same retrieval and generation pipeline without claim checking. Evaluation will measure answer correctness, retrieval recall@5, citation support, citation completeness, unsupported-claim rate, refusal precision and recall, and response time.

The MVP currently establishes functional correctness through deterministic unit tests and a live Ollama smoke test. A larger labeled benchmark remains future work; the presentation does not claim unmeasured accuracy gains.

## Project history and collaboration

This is an individual project by Louis Pierre. The work progressed from topic selection and a formal proposal to a revised proposal, an MVP, and this final submission. Feedback was incorporated by narrowing the scope to a testable local pipeline, adding hybrid retrieval, exposing evidence, and introducing a separate claim-verification stage.

## Repository structure

```text
app.py                 Streamlit interface
egra/documents.py      PDF and text parsing
egra/retrieval.py      BM25 and embedding retrieval
egra/qa.py             Answer generation and claim verification
egra/ollama.py         Local Ollama client
tests/                 Deterministic unit tests
```
