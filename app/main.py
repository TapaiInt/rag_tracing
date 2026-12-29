import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.rag.generator import get_llm
from app.rag.pipeline import answer_question
from app.rag.reranker import get_cohere_client
from app.rag.vectorstore import get_vectorstore, load_index_meta
from app.schemas import AskRequest, AskResponse, FeedbackRequest, FeedbackResponse
from app.tracing import check_langfuse, get_langfuse, shutdown_langfuse, trace_url



logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("rag_api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_settings()
    get_vectorstore()
    get_llm()
    get_cohere_client()
    check_langfuse()
    logger.info("RAG API ready (index_version=%s)", load_index_meta().get("index_version"))
    yield
    logger.info("RAG API shutting down")
    shutdown_langfuse()


app = FastAPI(title="RAG Tracing Sample", version=get_settings().app_version, lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    meta = load_index_meta()
    return {
        "status": "ok",
        "app_version": get_settings().app_version,
        "index_version": meta.get("index_version"),
        "chunks_in_index": get_vectorstore()._collection.count(),
    }


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        result = answer_question(
            request.question,
            user_id=request.user_id,
            session_id=request.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("Pipeline failed for question: %r", request.question)
        raise HTTPException(status_code=502, detail=f"Upstream error: {type(exc).__name__}")

    return AskResponse(
        trace_id=result["trace_id"],
        trace_url=trace_url(result["trace_id"]),
        answer=result["answer"],
        refused=result["refused"],
        sources=result["sources"],
        context=result["reranked"],
        model=result["llm"]["model"],
        usage=result["llm"]["usage"],
        timings_ms=result["timings_ms"],
        config=result["config"],
    )

@app.post("/feedback", response_model=FeedbackResponse, status_code=202)
def feedback(request: FeedbackRequest) -> FeedbackResponse:
    score_id = f"{request.trace_id}-user_feedback"
    get_langfuse().create_score(
        name="user_feedback",
        value=1 if request.helpful else 0,
        data_type="BOOLEAN",
        trace_id=request.trace_id,
        score_id=score_id,
        comment=request.comment,
    )
    logger.info("Feedback for trace %s: helpful=%s", request.trace_id, request.helpful)
    return FeedbackResponse(status="accepted", trace_id=request.trace_id, score_id=score_id)

