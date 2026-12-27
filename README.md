# Ask My Docs — Production-Grade RAG Pipeline

A grounded, evaluation-driven Retrieval-Augmented Generation (RAG) system built with **Hybrid Search (Dense + BM25)**, **Cross-Encoder Reranking**, **two-layer citation/abstention guardrails**, **versioned YAML prompts**, and an **automated Ragas CI quality gate** on GitHub Actions.

---

## Architecture

```text
Documents (.pdf, .md, .txt)
   │
   ▼
[Ingestion] pypdf + tiktoken (600-token chunks, 100 overlap)
   │        + gemini-embedding-001 ──► ChromaDB
   ▼
[Hybrid Retrieval] ChromaDB Vector Search + BM25Okapi
   │               ──► Custom Reciprocal Rank Fusion (RRF)
   ▼
[Reranking] cross-encoder/ms-marco-MiniLM-L6-v2 (Sigmoid scores)
   │
   ▼
[Guardrail Layer 1] Reranker threshold filter (min_rerank_score >= 0.001)
   │                └─► Immediate abstention if no chunks qualify (zero LLM cost)
   ▼
[Generation] Gemini (gemini-3.5-flash-lite) + Versioned YAML Prompt (prompts/v1.yaml)
   │         + Pydantic Structured Output (can_answer, answer, citations)
   ▼
[Guardrail Layer 2] Deterministic Python citation verifier
   │                └─► Abstains if any citation is missing or unverified
   ▼
Grounded Answer with Verified Inline Citations [source, p.page]
```

---

## Evaluation & CI Quality Gate

Every Pull Request targeting `main` automatically triggers **GitHub Actions** (`.github/workflows/eval.yml`), which ingests the document corpus from scratch, evaluates the pipeline against `eval/golden_dataset.json`, uploads `eval/latest_report.json` as an artifact, and **blocks merging** if any metric falls below threshold.

| Metric | Baseline (`v1.yaml`) | CI Gate Threshold | Status |
| :--- | :---: | :---: | :---: |
| **Faithfulness (Ragas)** | `0.9167` | `>= 0.85` | Passed |
| **Abstention Accuracy** | `1.0000` | `>= 0.90` | Passed |
| **Citation Accuracy Rate** | `1.0000` | `>= 0.90` | Passed |

---

## Key Engineering Decisions

* **Custom Reciprocal Rank Fusion (RRF):** Implemented rank-based fusion directly (`1 / (60 + rank)`) instead of relying on deprecated `EnsembleRetriever` wrappers, combining semantic retrieval with exact-match BM25 lookup for identifiers like `ERR_504_GATEWAY`.
* **Calibrated Two-Layer Hallucination Control:** Layer 1 filters completely off-topic queries before invoking the LLM; Layer 2 catches partial-keyword trap questions (e.g., asking for a sensor node's battery voltage when only RAM/flash specs exist) using Pydantic structured outputs and deterministic tag verification.
* **Prompt Versioning as Config:** Prompts, model names, retrieval `k` values, and score thresholds live in `prompts/v1.yaml` rather than hardcoded strings, enabling reproducible A/B testing across PRs.

---

## Project Structure

```text
production-rag-ask-my-docs/
├── .github/workflows/
│   └── eval.yml              # Automated Ragas CI gate on Pull Requests
├── data/
│   ├── company_handbook.md   # Technical handbook with exact error/CLI codes
│   └── wsn.pdf               # Wireless Sensor Networks research paper
├── eval/
│   ├── golden_dataset.json   # Labeled answerable + unanswerable test cases
│   └── run_eval.py           # Offline Ragas faithfulness & guardrail evaluator
├── prompts/
│   └── v1.yaml               # Versioned system prompt & pipeline parameters
├── src/
│   ├── ingest.py             # Document loader, token chunker & ChromaDB builder
│   ├── prompt_loader.py      # YAML prompt config loader
│   ├── retriever.py          # Hybrid BM25 + ChromaDB + RRF + Cross-Encoder
│   ├── rag_pipeline.py       # End-to-end RAG engine with 2-layer guardrails
│   └── query.py              # Interactive CLI for Q&A and score inspection
└── requirements.txt
```

---

## Quickstart (Local Setup)

1. **Clone the repository and create a virtual environment:**
   ```powershell
   git clone [https://github.com/Trish-op/production-rag-ask-my-docs.git](https://github.com/Trish-op/production-rag-ask-my-docs.git)
   cd production-rag-ask-my-docs
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(On macOS/Linux, activate with `source .venv/bin/activate`.)*

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure your API key:**
   Create a `.env` file in the project root:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key_here
   ```

4. **Ingest documents and run the interactive CLI:**
   ```powershell
   python src/ingest.py
   python -m src.query
   ```

5. **Run the offline evaluation suite locally:**
   ```powershell
   python -m eval.run_eval
   ```

---

## Tech Stack

`Python 3.13` • `LangChain` • `Google Gemini API` • `ChromaDB` • `rank-bm25` • `Sentence-Transformers (Cross-Encoder)` • `Pydantic` • `Ragas` • `GitHub Actions`