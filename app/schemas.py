from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    user_id: str | None = None
    session_id: str | None = None


class ChunkOut(BaseModel):
    chunk_id: str | None
    source: str | None
    text: str
    vector_rank: int
    vector_score: float
    rerank_rank: int | None = None
    rerank_score: float | None = None


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class AskResponse(BaseModel):
    trace_id: str | None
    trace_url: str | None
    answer: str
    refused: bool
    sources: list[str | None]
    context: list[ChunkOut]
    model: str
    usage: Usage
    timings_ms: dict[str, int]
    config: dict

class FeedbackRequest(BaseModel):
    trace_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    helpful: bool
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    status: str
    trace_id: str
    score_id: str

