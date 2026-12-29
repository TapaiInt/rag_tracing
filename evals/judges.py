"""F4.1: quality metrics and their LLM-as-judge prompts.

Each metric is judged by a separate LLM call. The judge writes its reasoning first,
then picks a score from 1 to 5. We store the score normalized to 0-1.
"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.config import get_settings
from app.rag.prompts import format_context

JUDGE_VERSION = "judge-v1"  # change this whenever you edit a rubric or the judge model


@dataclass(frozen=True)
class Metric:
    name: str
    definition: str           # one sentence: what the metric asks
    inputs: tuple[str, ...]   # what the judge sees: "question", "context", "answer"
    rubric: str               # what 1..5 mean


METRICS: dict[str, Metric] = {
    "faithfulness": Metric(
        name="faithfulness",
        definition="Is every claim in the answer supported by the context? (catches hallucination)",
        inputs=("context", "answer"),
        rubric="""5 = Every factual claim in the answer is stated in the context.
4 = All main claims are in the context; one small detail is only implied.
3 = Some claims are in the context, but at least one claim is not.
2 = Most claims are not in the context.
1 = The answer contradicts the context or is invented.
Notes:
- An answer that only says it doesn't know makes no claims: score it 5.
- Source tags like "Sources: [file.md#1]" are not claims; ignore them.
- Do not use your own knowledge. A true fact that is not in the context is NOT supported.""",
    ),
    "context_relevance": Metric(
        name="context_relevance",
        definition="Does the retrieved context contain what is needed to answer the question? (catches retrieval problems)",
        inputs=("question", "context"),
        rubric="""5 = The context contains everything needed to fully answer the question.
4 = The context contains the key information, plus some unrelated chunks.
3 = The context answers only part of the question.
2 = The context is about the same general topic but does not answer the question.
1 = The context is unrelated to the question, or empty.""",
    ),
    "answer_relevance": Metric(
        name="answer_relevance",
        definition="Does the answer directly address the question that was asked? (catches evasive or off-topic answers)",
        inputs=("question", "answer"),
        rubric="""5 = The answer directly and completely answers the question.
4 = The answer answers the question, with a small gap or some extra text.
3 = The answer is vague or answers only part of the question.
2 = The answer is mostly about something else.
1 = The answer does not address the question, or says it doesn't know.
Notes:
- Judge relevance only, not correctness. A wrong but on-topic answer can still score high.""",
    ),
}

SYSTEM_TEMPLATE = """You are a strict evaluator of a question-answering assistant for company employees.
The assistant answers questions using chunks retrieved from company documents.

You grade exactly ONE property: {name}.
Definition: {definition}

Rubric:
{rubric}

Rules:
- Grade only {name}. Ignore style, length and every other property.
- Use only the text shown to you.
- First write your reasoning in 2-3 sentences, then give the score."""


class Verdict(BaseModel):
    reasoning: str = Field(description="2-3 sentences explaining the grade. Written before the score.")
    score: Literal[1, 2, 3, 4, 5] = Field(description="The grade from the rubric.")


@dataclass
class JudgeResult:
    metric: str
    raw_score: int     # 1..5, as the judge gave it
    score: float       # 0..1, what we store
    reasoning: str


def normalize(raw_score: int) -> float:
    return (raw_score - 1) / 4


@lru_cache
def get_judge_llm() -> ChatOpenAI:
    s = get_settings()
    return ChatOpenAI(
        model=s.judge_model,
        api_key=s.openai_api_key,
        temperature=0,
        timeout=60,
        max_retries=2,
    )


def build_messages(metric: Metric, question: str, chunks: list[dict], answer: str) -> list:
    values = {
        "question": question,
        "context": format_context(chunks) or "(no context was retrieved)",
        "answer": answer,
    }
    parts = [f"<{key}>\n{values[key]}\n</{key}>" for key in metric.inputs]
    system = SYSTEM_TEMPLATE.format(name=metric.name, definition=metric.definition, rubric=metric.rubric)
    return [SystemMessage(content=system), HumanMessage(content="\n\n".join(parts))]


def judge(metric_name: str, question: str, chunks: list[dict], answer: str,
          callbacks: list[BaseCallbackHandler] | None = None) -> JudgeResult:
    metric = METRICS[metric_name]
    llm = get_judge_llm().with_structured_output(Verdict, method="json_schema", strict=True)
    verdict: Verdict = llm.invoke(
        build_messages(metric, question, chunks, answer),
        config={"run_name": f"judge-{metric.name}", "callbacks": callbacks or []},
    )
    return JudgeResult(
        metric=metric.name,
        raw_score=verdict.score,
        score=normalize(verdict.score),
        reasoning=verdict.reasoning,
    )


def judge_all(question: str, chunks: list[dict], answer: str,
              callbacks: list[BaseCallbackHandler] | None = None) -> dict[str, JudgeResult]:
    return {name: judge(name, question, chunks, answer, callbacks) for name in METRICS}


# --- demo: hand-made cases where we know what a good judge must say ---

LEAVE = {"chunk_id": "leave_policy.md#1", "text": "## Annual leave\nFull-time employees receive 24 days of paid annual leave per calendar year. Leave accrues monthly at a rate of 2 days per month."}
FLIGHTS = {"chunk_id": "expense_policy.md#1", "text": "## Flights\nEconomy class is required for flights shorter than 6 hours. Business class is allowed for flights of 6 hours or longer, but only with written approval from a director."}
LEAVE_Q = "How many days of paid annual leave do full-time employees get?"

DEMO_CASES = [
    {"name": "good answer", "question": LEAVE_Q, "chunks": [LEAVE],
     "answer": "Full-time employees get 24 days of paid annual leave per calendar year. Sources: [leave_policy.md#1]",
     "expect": {"faithfulness": "high", "context_relevance": "high", "answer_relevance": "high"}},
    {"name": "hallucination", "question": LEAVE_Q, "chunks": [LEAVE],
     "answer": "Full-time employees get 30 days of paid annual leave, plus 5 bonus days after two years. Sources: [leave_policy.md#1]",
     "expect": {"faithfulness": "low", "context_relevance": "high", "answer_relevance": "high"}},
    {"name": "bad retrieval, refusal", "question": LEAVE_Q, "chunks": [FLIGHTS],
     "answer": "I don't know based on the company documents.",
     "expect": {"faithfulness": "high", "context_relevance": "low", "answer_relevance": "low"}},
    {"name": "off-topic answer", "question": LEAVE_Q, "chunks": [LEAVE, FLIGHTS],
     "answer": "Business class is allowed for flights of 6 hours or longer with director approval. Sources: [expense_policy.md#1]",
     "expect": {"faithfulness": "high", "context_relevance": "high", "answer_relevance": "low"}},
]


def check(expect: str, score: float) -> str:
    ok = score >= 0.75 if expect == "high" else score <= 0.25
    return "ok " if ok else "BAD"


def run_demo() -> int:
    bad = 0
    print(f"judge={get_settings().judge_model} {JUDGE_VERSION}")
    for case in DEMO_CASES:
        print(f"\n== {case['name']}")
        results = judge_all(case["question"], case["chunks"], case["answer"])
        for name, r in results.items():
            mark = check(case["expect"][name], r.score)
            bad += mark == "BAD"
            print(f"  [{mark}] {name:18} {r.raw_score}/5 -> {r.score:.2f} (expect {case['expect'][name]})  {r.reasoning[:90]}")
    print(f"\n{bad} unexpected grade(s)")
    return bad


def run_live(question: str) -> None:
    from app.rag.pipeline import answer_question
    from app.tracing import get_langfuse

    result = answer_question(question, user_id="judge-demo")
    get_langfuse().flush()
    print(f"answer: {result['answer']}\ntrace:  {result['trace_id']}\n")
    for name, r in judge_all(question, result["reranked"], result["answer"]).items():
        print(f"{name:18} {r.raw_score}/5 -> {r.score:.2f}  {r.reasoning}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the LLM judges.")
    parser.add_argument("--ask", metavar="QUESTION", help="run the real pipeline for this question, then judge it")
    parser.add_argument("--show-prompt", metavar="METRIC", choices=list(METRICS), help="print one judge prompt and exit")
    args = parser.parse_args()

    if args.show_prompt:
        case = DEMO_CASES[0]
        for m in build_messages(METRICS[args.show_prompt], case["question"], case["chunks"], case["answer"]):
            print(f"===== {m.type.upper()} =====\n{m.content}")
        return
    if args.ask:
        run_live(args.ask)
        return
    raise SystemExit(1 if run_demo() else 0)


if __name__ == "__main__":
    main()
