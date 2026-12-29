import argparse

from langchain_core.prompts import ChatPromptTemplate
from langfuse.model import ChatPromptClient
from langfuse.api import Prompt_Chat

from app.config import get_settings
from app.tracing import PROMPT_COOLDOWN, get_langfuse



LOCAL_PROMPT_VERSION = "local-v1"
REFUSAL_TEXT = "I don't know based on the company documents."

# Langfuse format: variables use double braces {{name}}.
SYSTEM_TEMPLATE = """You are an assistant that answers questions from Northwind Labs employees about company policies.

Rules:
1. Use ONLY the information in the context below. Do not use outside knowledge.
2. If the context does not contain the answer, reply with exactly: "{{refusal_text}}" and nothing else.
3. Keep the answer short: 1 to 3 sentences. Include exact numbers from the context.
4. End with the IDs of the chunks you used, like: Sources: [leave_policy.md#1]

Context:
{{context}}"""

HUMAN_TEMPLATE = "Question: {{question}}"

LOCAL_MESSAGES = [
    {"role": "system", "content": SYSTEM_TEMPLATE},
    {"role": "user", "content": HUMAN_TEMPLATE},
]


def local_prompt() -> ChatPromptClient:
    """The built-in prompt, wrapped like a Langfuse prompt. Never touches the network."""
    return ChatPromptClient(
        Prompt_Chat(
            name=get_settings().prompt_name,
            prompt=LOCAL_MESSAGES,
            type="chat",
            version=0,
            config={},
            labels=[],
            tags=[],
        ),
        is_fallback=True,
    )


def load_prompt() -> ChatPromptClient:
    if PROMPT_COOLDOWN.active():
        return local_prompt()
    try:
        prompt = get_langfuse().get_prompt(
            get_settings().prompt_name,
            type="chat",
            cache_ttl_seconds=60,
            max_retries=0,
            fetch_timeout_seconds=3,
        )
    except Exception as exc:
        PROMPT_COOLDOWN.trip(type(exc).__name__)
        return local_prompt()
    PROMPT_COOLDOWN.ok()
    return prompt



def prompt_version(prompt: ChatPromptClient) -> str:
    return LOCAL_PROMPT_VERSION if prompt.is_fallback else f"v{prompt.version}"


def build_prompt(prompt: ChatPromptClient | None = None) -> ChatPromptTemplate:
    prompt = prompt or load_prompt()
    template = ChatPromptTemplate.from_messages(prompt.get_langchain_prompt())
    template = template.partial(refusal_text=REFUSAL_TEXT)
    template.metadata = {"langfuse_prompt": prompt}
    return template


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{c['chunk_id']}]\n{c['text']}" for c in chunks)


def main() -> None:
    from app.rag.reranker import rerank
    from app.rag.retriever import retrieve

    parser = argparse.ArgumentParser(description="Show the exact messages that would be sent to the LLM.")
    parser.add_argument("question")
    args = parser.parse_args()

    chunks = rerank(args.question, retrieve(args.question))
    prompt = load_prompt()
    messages = build_prompt(prompt).format_messages(context=format_context(chunks), question=args.question)
    for m in messages:
        print(f"===== {m.type.upper()} =====")
        print(m.content)
    print(f"===== prompt={prompt.name} {prompt_version(prompt)}, ~{sum(len(m.content) for m in messages) // 4} tokens =====")
    get_langfuse().flush()


if __name__ == "__main__":
    main()
