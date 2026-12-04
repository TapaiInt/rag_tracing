# 00 — Overview, Spec and Roadmap

This is the master document. Read it first. It explains **what** we build and **why**. The module documents (01 to 06) explain **how**, step by step, with code.

---

## 1. Goal in one paragraph

We build a small RAG (Retrieval-Augmented Generation) API and **instrument every step with tracing**, so that for any question we can see: which chunks were retrieved, how the reranker reordered them, the exact prompt sent to the LLM, the response, and the token cost (**Part A**). Then we **score quality automatically** with an LLM-as-judge and store the scores over time, so we can answer questions like *"quality dropped on Tuesday — what changed?"* (**Part B**). Finally, we apply the same pattern to your real RAG application.

---

## 2. How to use this guide

1. Do the modules **in order**: 01 → 02 → 03 → 04 → 05 → 06. Each one builds on the one before.
2. **Type every code block yourself.** Don't copy-paste. Typing is how you remember it.
3. Every feature has the same layout:
   - **What**: what the feature does
   - **Why**: why we need it
   - **File**: exactly which file to create or edit
   - **Code**: the code to type
   - **How it works**: line-by-line explanation
   - **Test it**: a command to run and what you should see
   - **Explain it in one line**: a sentence you can use to explain it to someone else
4. Don't move on until the **Test it** step passes.
5. Module 02 builds the RAG app **without** tracing. Module 03 **adds** tracing to it. This is on purpose: the changes in Module 03 are exactly the changes you will later make to your real app.

---

## 3. Decisions already made

| Topic | Decision | Reason |
|---|---|---|
| RAG framework | LangChain (LangGraph notes in Module 06) | Your existing app uses it |
| API server | FastAPI | Your existing app uses it |
| LLM | OpenAI (`gpt-4o-mini` by default) | Your existing app uses it |
| Embeddings | OpenAI `text-embedding-3-small` | Cheap, good quality |
| Vector store | Chroma (local, persisted to disk) | Your existing app uses it |
| Reranker | Cohere Rerank (`rerank-v3.5`) | Your existing app uses it |
| Tracing tool | Langfuse, self-hosted with Docker (server v4.x) | Free, open source, your data stays local |
| Langfuse SDK | Python SDK **v5** (needs Python ≥ 3.11, server ≥ 4.59, langchain-core 1.x) | Matches the v4 server; older SDKs can have data delayed by up to 15 minutes |
| Quality metric | LLM-as-judge + a few free heuristic scores | Semantic quality without human labeling |
| Alerting | Manual dashboard + report script (no auto-alerts yet) | Prototype scale |
| Scale | Prototype (< 1k questions/day) | Judge every trace, no sampling needed |
| Practice approach | Sample app in this folder first, then the real app | Safe sandbox |

---

## 4. Architecture

```
                 POST /ask                ┌─────────────────────────────────────┐
  user / script ───────────► FastAPI ───► │ RAG pipeline                        │
                 ◄─────────── app         │  retrieve ──► rerank ──► generate   │
                 answer +     │           └────┬───────────┬───────────┬────────┘
                 trace_id     │                │           │           │
                              │             Chroma      Cohere      OpenAI
                              │           (vectors)   (rerank)      (LLM)
                              │
                              │ traces sent in background (batched, non-blocking)
                              ▼
                     ┌──────────────────┐    reads traces    ┌───────────────────┐
                     │ Langfuse         │ ◄────────────────► │ Eval job          │
                     │ (Docker, :3000)  │    writes scores   │ (LLM-as-judge)    │
                     └────────┬─────────┘                    └─────────┬─────────┘
                              │ UI: traces, scores,                    │ rows
                              │ dashboards, prompts                    ▼
                              ▼                               ┌───────────────────┐
                             you  ◄────────────────────────── │ SQLite + report   │
                                    "what happened Tuesday?"  │ quality_report.py │
                                                              └───────────────────┘
```

**Data flow for one question:**

1. The client calls `POST /ask` with a question.
2. FastAPI opens a **trace** called `rag-query` and attaches user, session, version and config metadata to it.
3. `retrieve` gets the top-k chunks from Chroma. This is recorded as a span, with the chunks and their vector scores.
4. `rerank` sends the chunks to Cohere and keeps the top-n. This is recorded as a span, with the order before and after.
5. `generate` fills the prompt (pulled from Langfuse prompt management) and calls OpenAI. This is recorded as a generation, with the prompt, response, tokens and cost.
6. The response returns the answer and the `trace_id`. The trace is sent to Langfuse in the background.
7. Later, the **eval job** reads new traces, asks a judge LLM to score them, and writes the scores back to Langfuse and to SQLite.
8. You look at Langfuse dashboards or run `quality_report.py` to see trends and find root causes.

---

## 5. Modules

| # | Module | Part | Output | Doc |
|---|---|---|---|---|
| M1 | Infrastructure and project setup | — | Langfuse running, Python project ready, keys verified | [01-infra-setup.md](01-infra-setup.md) |
| M2 | Sample RAG app (no tracing) | — | Working `POST /ask` API | [02-rag-app.md](02-rag-app.md) |
| M3 | Tracing instrumentation | A | Every step visible in Langfuse | [03-tracing.md](03-tracing.md) |
| M4 | Quality evaluation (LLM-as-judge) | B | Scores on every trace | [04-evaluation.md](04-evaluation.md) |
| M5 | Quality over time and root cause | B | Trend report and "what changed" analysis | [05-quality-analysis.md](05-quality-analysis.md) |
| M6 | Integrate with your existing RAG app | A+B | Real app traced and evaluated | [06-integrate-existing-app.md](06-integrate-existing-app.md) |

---

## 6. Full feature list

### M1 — Infrastructure
- **F1.1** Install prerequisites (Python, Docker, Git, API keys)
- **F1.2** Run Langfuse in Docker
- **F1.3** Create a Langfuse project and API keys
- **F1.4** Python project skeleton (venv, dependencies, folders)
- **F1.5** Configuration (`.env`, `app/config.py`)
- **F1.6** Setup smoke test (`scripts/check_setup.py`)

### M2 — Sample RAG app
- **F2.1** Sample documents and golden questions
- **F2.2** Vector store connection
- **F2.3** Ingestion script (load → chunk → embed → store)
- **F2.4** Retriever (with vector scores)
- **F2.5** Reranker (Cohere)
- **F2.6** Prompt template
- **F2.7** Generator (LLM call, token usage)
- **F2.8** Pipeline (retrieve → rerank → generate)
- **F2.9** FastAPI endpoint `POST /ask`
- **F2.10** Batch question sender

### M3 — Tracing (Part A)
- **F3.1** Langfuse client lifecycle in FastAPI
- **F3.2** One trace per request, with user, session, version, tags and metadata
- **F3.3** Trace the retrieval step (which chunks, which scores)
- **F3.4** Trace the reranker (order before and after)
- **F3.5** Trace the prompt, response and tokens (LangChain callback)
- **F3.6** Prompt management and prompt-version linking
- **F3.7** Return `trace_id` in the API, plus a user feedback endpoint
- **F3.8** Verify every Part A question in the Langfuse UI
- **F3.9** Resilience: the app keeps working when Langfuse is down

### M4 — Evaluation (Part B)
- **F4.1** Metric definitions and judge prompts
- **F4.2** Local results store (SQLite)
- **F4.3** Fetch traces and build evaluation samples
- **F4.4** Eval runner: judge, then push scores to Langfuse
- **F4.5** Free heuristic scores
- **F4.6** Schedule the eval job
- **F4.7** Calibrate the judge against your own labels

### M5 — Quality over time
- **F5.1** Langfuse dashboard for score trends
- **F5.2** Load eval results into pandas
- **F5.3** Daily trend report (+ optional chart)
- **F5.4** "What happened on day X / after time T?" analysis
- **F5.5** Compare quality by one config dimension
- **F5.6** Degradation drill (break it on purpose, then find the cause)
- **F5.7** Investigation playbook

### M6 — Integrate with the existing app
- **F6.1** Integration checklist
- **F6.2** LangChain / LangGraph specifics
- **F6.3** Adapting the eval job to your trace shape
- **F6.4** Production concerns (PII, sampling, rollout)

---

## 7. Specification

### 7.1 Functional requirements

| ID | Requirement | Feature |
|---|---|---|
| FR-A1 | Each `/ask` call produces exactly one trace named `rag-query` | F3.2 |
| FR-A2 | The trace records the retrieved chunks with `chunk_id`, `source`, text, vector rank and vector score | F3.3 |
| FR-A3 | The trace records the reranked chunks with new rank, rerank score, and the order before and after | F3.4 |
| FR-A4 | The trace records the exact messages sent to the LLM | F3.5 |
| FR-A5 | The trace records the LLM response, input/output/total tokens and cost | F3.5 |
| FR-A6 | The trace records the prompt name and version used | F3.6 |
| FR-A7 | The trace records user_id, session_id, app version and config metadata | F3.2 |
| FR-A8 | The API returns `trace_id` and `trace_url` | F3.7 |
| FR-B1 | Each `rag-query` trace gets `faithfulness`, `context_relevance` and `answer_relevance` scores (0–1) | F4.4 |
| FR-B2 | Each trace gets free heuristic scores: `refusal` and `top_rerank_score` | F4.5 |
| FR-B3 | Users can send thumbs up/down feedback, which is stored as score `user_feedback` | F3.7 |
| FR-B4 | Scores are stored with trace time and config metadata for later analysis | F4.2 |
| FR-B5 | A report shows the daily average of each score | F5.3 |
| FR-B6 | A report compares a bad window to a baseline and lists config dimensions that changed | F5.4 |
| FR-B7 | The eval job is idempotent: running it twice never scores a trace twice | F4.2, F4.4 |

### 7.2 Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-1 | Tracing must not block the response. The SDK sends traces in background batches. |
| NFR-2 | If Langfuse is down, `/ask` still answers (prompt fallback + non-blocking export). |
| NFR-3 | Evaluation runs outside the request path, so users never wait for the judge. |
| NFR-4 | Secrets live only in `.env`, which is never committed. |
| NFR-5 | Every config value that can affect quality is recorded on the trace. |

### 7.3 Trace data model (what one trace looks like)

```
Trace: rag-query
│  user_id, session_id, version (app_version), tags ["rag", "dev"]
│  metadata: llm_model, embedding_model, rerank_model, top_k, rerank_top_n,
│            chunk_size, chunk_overlap, index_version, prompt_name, prompt_version
│  input:  {"question": "..."}
│  output: {"answer": "...", "sources": [...]}
│
├── span: rag-query                 (root span, opened in FastAPI)
│   ├── span: retrieve              input: question, k
│   │                               output: [chunk_id, source, text, vector_rank, vector_score] x k
│   ├── span: rerank                input: question, chunks
│   │                               output: top-n chunks + rerank_rank, rerank_score
│   │                               metadata: order_before, order_after, model
│   └── chain: generate             (LangChain, via CallbackHandler)
│       ├── ChatPromptTemplate      linked to Langfuse prompt "rag-answer" vN
│       └── generation: ChatOpenAI  input: messages, output: answer
│                                   usage: input/output/total tokens, cost
│
└── scores (added later by the eval job or by users)
    faithfulness, context_relevance, answer_relevance,
    refusal, top_rerank_score, user_feedback
```

### 7.4 Score definitions

| Score | Type | Range | Meaning | Produced by |
|---|---|---|---|---|
| `faithfulness` | NUMERIC | 0–1 | Is the answer supported by the retrieved context? (catches hallucination) | LLM judge |
| `context_relevance` | NUMERIC | 0–1 | Are the retrieved chunks relevant to the question? (catches retrieval problems) | LLM judge |
| `answer_relevance` | NUMERIC | 0–1 | Does the answer actually address the question? | LLM judge |
| `refusal` | BOOLEAN | 0/1 | Did the model say "I don't know"? (a spike means retrieval broke) | Heuristic |
| `top_rerank_score` | NUMERIC | 0–1 | Cohere's confidence in the best chunk (a drop means the index or query changed) | Heuristic |
| `user_feedback` | BOOLEAN | 0/1 | Thumbs up / down from the user | API |

The judge returns 1–5. We normalize to 0–1 with `(score - 1) / 4`.

### 7.5 Trace metadata = root-cause dimensions

When quality drops, you slice traces by these fields to see what changed.

| Field | Source | Example of what it catches |
|---|---|---|
| `app_version` | `.env` `APP_VERSION` | A code deploy broke something |
| `prompt_version` | Langfuse prompt management | Someone edited the prompt |
| `llm_model` | `.env` | Model switched to a cheaper one |
| `embedding_model` | `.env` | Embeddings changed, but the index was not rebuilt |
| `rerank_model` | `.env` | Reranker changed |
| `top_k`, `rerank_top_n` | `.env` | Retrieval settings were changed |
| `chunk_size`, `chunk_overlap` | `index_meta.json` (written by ingest) | Index rebuilt with bad chunking |
| `index_version` | `index_meta.json` | New documents were ingested |

### 7.6 Definition of done

**Part A is done when:** you open any trace in Langfuse and can point to (1) the retrieved chunks with scores, (2) the reranked order, (3) the exact prompt, (4) the response, (5) tokens and cost, and (6) the prompt version.

**Part B is done when:** you can break the system on purpose (Module 05, F5.6), run the eval job, and the report shows both the drop **and** which dimension changed, with links to the worst traces.

---

## 8. Final folder structure

```
RAG_tracing/
├── .env                     # your secrets (never commit)
├── .env.example             # template without secrets
├── .gitignore
├── requirements.txt
├── PLAN.md                  # index
├── docs/                    # this guide
├── data/
│   ├── docs/                # source documents (.md / .txt)
│   └── eval_questions.json  # golden questions
├── chroma_db/               # created by ingest (vector index + index_meta.json)
├── eval_results.db          # created by eval job (SQLite)
├── app/
│   ├── __init__.py
│   ├── config.py            # settings from .env
│   ├── schemas.py           # API request/response models
│   ├── tracing.py           # builds trace metadata (M3)
│   ├── main.py              # FastAPI app
│   └── rag/
│       ├── __init__.py
│       ├── vectorstore.py   # Chroma connection + index metadata
│       ├── retriever.py     # retrieve step
│       ├── reranker.py      # rerank step
│       ├── prompts.py       # prompt template (local in M2, Langfuse in M3)
│       ├── generator.py     # LLM call
│       └── pipeline.py      # retrieve → rerank → generate
├── scripts/
│   ├── __init__.py
│   ├── check_setup.py       # verify keys and services
│   ├── ingest.py            # build the vector index
│   ├── create_prompt.py     # push the prompt to Langfuse (M3)
│   └── send_questions.py    # send golden questions to the API
├── evals/
│   ├── __init__.py
│   ├── judges.py            # judge prompts + LLM judge
│   ├── store.py             # SQLite results store
│   ├── fetch.py             # read traces from Langfuse
│   ├── run_eval.py          # the eval job (CLI)
│   └── calibrate.py         # compare judge vs your labels
└── analysis/
    ├── __init__.py
    └── quality_report.py    # trends + "what happened" analysis
```

---

## 9. Implementation roadmap

| Step | Do this | Done when |
|---|---|---|
| 1 | M1: F1.1 – F1.6 | `check_setup.py` prints OK for Langfuse, OpenAI and Cohere |
| 2 | M2: F2.1 – F2.3 | `ingest.py` prints the number of chunks stored |
| 3 | M2: F2.4 – F2.8 | The pipeline answers a question from a Python shell |
| 4 | M2: F2.9 – F2.10 | `send_questions.py` gets answers from the API |
| 5 | M3: F3.1 – F3.5 | A trace with retrieve / rerank / generate appears in Langfuse |
| 6 | M3: F3.6 – F3.9 | The prompt version is linked, `trace_id` is returned, the app survives Langfuse being down |
| 7 | M4: F4.1 – F4.5 | Scores appear on traces in Langfuse and rows appear in SQLite |
| 8 | M4: F4.6 – F4.7 | The job is scheduled and the judge is checked against your labels |
| 9 | M5: F5.1 – F5.5 | The report shows trends and comparisons |
| 10 | M5: F5.6 – F5.7 | You broke it on purpose and the report found the cause |
| 11 | M6 | Your real app is traced and evaluated |

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **Trace** | Everything that happened for one request (one question → one trace). |
| **Span / Observation** | One step inside a trace (retrieve, rerank, LLM call). Spans can be nested. |
| **Generation** | A special span for an LLM call. It holds the model, tokens and cost. |
| **Score** | A number or label attached to a trace (for example, faithfulness = 0.75). |
| **Chunk** | A piece of a document, small enough to embed and retrieve. |
| **Embedding** | A vector of numbers representing the meaning of a text. |
| **Vector score** | How similar a chunk is to the question in embedding space. |
| **Reranker** | A second model that reads the question and each chunk together and reorders them more accurately than vector search. |
| **LLM-as-judge** | Using an LLM, guided by a rubric, to grade another LLM's output. |
| **Faithfulness** | Whether the answer is grounded in the retrieved context (the opposite of hallucination). |
| **Golden questions** | A fixed set of test questions you rerun to compare versions. |
| **Root-cause dimension** | A metadata field you can group by to find what changed. |

---

## 11. Known limits and what won't work out of the box

| Problem | Why | Solution in this plan |
|---|---|---|
| A plain Python reranker function is not traced by the LangChain callback | The callback only sees LangChain Runnables | `@observe` decorator (F3.4) |
| `as_retriever()` does not expose similarity scores | The LangChain retriever returns documents only | Custom `retrieve` with `similarity_search_with_relevance_scores` (F2.4) |
| Chroma's embedding call is not shown as a generation | It does not run through the LangChain callback | Accept it (embedding cost is tiny) or add a manual span |
| The judge is noisy with small samples | 5 traces/day says almost nothing | Use golden questions in batches (F2.10) and calibrate the judge (F4.7) |
| A brand-new trace is not readable right away | Langfuse ingests asynchronously | The eval job skips traces younger than 2 minutes (F4.4) |
| The judge costs tokens | Every metric is an extra LLM call | Cheap judge model, plus sampling once volume grows |
| A score drop doesn't say *why* | Scores are just numbers | Config metadata on every trace (F3.2) + report (F5.4) |
| Nobody sees a drop until someone looks | No alerting at prototype stage | Scheduled job + report; add alerts later (Module 06) |
