import argparse

from langchain_core.prompts import ChatPromptTemplate

PROMPT_VERSION = "local-v1"
REFUSAL_TEXT = "I don't know based on the company documents."

SYSTEM_TEMPLATE = """You are an assistant that answers questions from Northwind Labs employees about company policies.

Rules:
1. Use ONLY the information in the context below. Do not use outside knowledge.
2. If the context does not contain the answer, reply with exactly: "{refusal_text}" and nothing else.
3. Keep the answer short: 1 to 3 sentences. Include exact numbers from the context.
4. End with the IDs of the chunks you used, like: Sources: [leave_policy.md#1]

Context:
{context}"""

HUMAN_TEMPLATE = "Question: {question}"

def build_prompt() -> ChatPromptTemplate:
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_TEMPLATE),
        ("human", HUMAN_TEMPLATE),
    ])
    return prompt.partial(refusal_text=REFUSAL_TEXT)


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['chunk_id']}]\n{c['text']}" for c in chunks)


def main() -> None:
    from app.rag.reranker import rerank
    from app.rag.retriever import retrieve

    parser = argparse.ArgumentParser(description="Show the exact messages that would be sent to the LLM.")
    parser.add_argument("question")
    args = parser.parse_args()

    chunks = rerank(args.question, retrieve(args.question))
    messages = build_prompt().format_messages(context=format_context(chunks), question=args.question)
    for m in messages:
        print(f"===== {m.type.upper()} =====")
        print(m.content)
    print(f"===== prompt_version={PROMPT_VERSION}, ~{sum(len(m.content) for m in messages) // 4} tokens =====")


if __name__ == "__main__":
    main()