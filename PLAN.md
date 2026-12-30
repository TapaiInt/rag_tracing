# RAG Tracing — Plan Index

Full plan, spec, modules, feature list and roadmap: [docs/00-overview.md](docs/00-overview.md)

## How we work
- One feature at a time, in order (F1.1 → F1.2 → ... → F6.4).
- For each feature, Claude gives: what, why, which file, code, how it works, how to test, one-line explanation.
- You type the code yourself, run the test step, then ask for the next feature.
- Every delivered feature is saved in [docs/features/](docs/features/) for revisiting.

## Feature files

| Feature | File | Status |
|---|---|---|
| F1.1 Install prerequisites | [F1.1-install-prerequisites.md](docs/features/F1.1-install-prerequisites.md) | delivered |
| F1.2 Run Langfuse in Docker | [F1.2-run-langfuse-docker.md](docs/features/F1.2-run-langfuse-docker.md) | delivered |
| F1.3 Langfuse project + API keys | [F1.3-langfuse-project-keys.md](docs/features/F1.3-langfuse-project-keys.md) | delivered |
| F1.4 Python project skeleton | [F1.4-python-project-skeleton.md](docs/features/F1.4-python-project-skeleton.md) | delivered |
| F1.5 Configuration (.env + config.py) | [F1.5-configuration.md](docs/features/F1.5-configuration.md) | delivered |
| F1.6 Setup smoke test | [F1.6-setup-smoke-test.md](docs/features/F1.6-setup-smoke-test.md) | delivered |
| F2.1 Sample docs + golden questions | [F2.1-sample-docs-questions.md](docs/features/F2.1-sample-docs-questions.md) | delivered |
| F2.2 Vector store connection | [F2.2-vector-store.md](docs/features/F2.2-vector-store.md) | delivered |
| F2.3 Ingestion script | [F2.3-ingestion.md](docs/features/F2.3-ingestion.md) | delivered |
| F2.4 Retriever | [F2.4-retriever.md](docs/features/F2.4-retriever.md) | delivered |
| F2.5 Reranker | [F2.5-reranker.md](docs/features/F2.5-reranker.md) | delivered |
| F2.6 Prompt | [F2.6-prompt.md](docs/features/F2.6-prompt.md) | delivered |
| F2.7 Generator | [F2.7-generator.md](docs/features/F2.7-generator.md) | delivered |
| F2.8 Pipeline | [F2.8-pipeline.md](docs/features/F2.8-pipeline.md) | delivered |
| F2.9 FastAPI /ask | [F2.9-fastapi-ask.md](docs/features/F2.9-fastapi-ask.md) | delivered |
| F2.10 Batch question sender | [F2.10-send-questions.md](docs/features/F2.10-send-questions.md) | delivered |
| F3.1 Langfuse client lifecycle | [F3.1-langfuse-lifecycle.md](docs/features/F3.1-langfuse-lifecycle.md) | delivered |
| F3.2 One trace per request | [F3.2-trace-per-request.md](docs/features/F3.2-trace-per-request.md) | delivered |
| F3.3 Trace retrieval | [F3.3-trace-retrieval.md](docs/features/F3.3-trace-retrieval.md) | delivered |
| F3.4 Trace reranking | [F3.4-trace-reranking.md](docs/features/F3.4-trace-reranking.md) | delivered |
| F3.5 Trace generation | [F3.5-trace-generation.md](docs/features/F3.5-trace-generation.md) | delivered |
| F3.6 Prompt versioning | [F3.6-prompt-versioning.md](docs/features/F3.6-prompt-versioning.md) | delivered |
| F3.7 trace_id + feedback | [F3.7-trace-id-feedback.md](docs/features/F3.7-trace-id-feedback.md) | delivered |
| F3.8 Verify Part A | [F3.8-verify-part-a.md](docs/features/F3.8-verify-part-a.md) | delivered |
| F3.9 Resilience | [F3.9-resilience.md](docs/features/F3.9-resilience.md) | delivered |
| F4.1 Metric definitions + judge prompts | [F4.1-metric-definitions.md](docs/features/F4.1-metric-definitions.md) | delivered |
| F4.2 Local results store | [F4.2-results-store.md](docs/features/F4.2-results-store.md) | delivered |
| F4.3 Fetch traces + samples | [F4.3-fetch-traces.md](docs/features/F4.3-fetch-traces.md) | delivered |
| F4.4 Eval runner | [F4.4-eval-runner.md](docs/features/F4.4-eval-runner.md) | delivered |
| F4.5 Heuristic scores | [F4.5-heuristic-scores.md](docs/features/F4.5-heuristic-scores.md) | delivered |
| F4.6 Schedule the eval job | [F4.6-schedule-eval.md](docs/features/F4.6-schedule-eval.md) | delivered |
| F4.7 Calibrate the judge | [F4.7-calibrate-judge.md](docs/features/F4.7-calibrate-judge.md) | delivered |
| F5.1 Langfuse dashboard | [F5.1-langfuse-dashboard.md](docs/features/F5.1-langfuse-dashboard.md) | delivered |

## Progress

| Module | Features | Status |
|---|---|---|
| M1 Infrastructure | F1.1 – F1.6 | not started |
| M2 Sample RAG app | F2.1 – F2.10 | not started |
| M3 Tracing (Part A) | F3.1 – F3.9 | not started |
| M4 Evaluation (Part B) | F4.1 – F4.7 | not started |
| M5 Quality over time (Part B) | F5.1 – F5.7 | not started |
| M6 Integrate existing app | F6.1 – F6.4 | not started |

## Stack
LangChain + FastAPI + OpenAI + Chroma + Cohere Rerank, Langfuse self-hosted (Docker), LLM-as-judge, prototype scale, manual dashboard/report (no auto-alerts).
