import argparse

from langfuse.model import ChatPromptClient

from app.config import get_settings
from app.rag.prompts import LOCAL_MESSAGES
from app.tracing import get_langfuse


def as_pairs(messages: list[dict]) -> list[tuple[str, str]]:
    return [(m["role"], m["content"]) for m in messages]


def current_version(name: str, label: str) -> ChatPromptClient | None:
    try:
        return get_langfuse().get_prompt(name, label=label, type="chat",
                                         cache_ttl_seconds=0, max_retries=0)
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload the local RAG prompt to Langfuse prompt management.")
    parser.add_argument("--label", default="production", help="label to put on the new version")
    parser.add_argument("--message", default=None, help="commit message for the new version")
    args = parser.parse_args()

    s = get_settings()
    current = current_version(s.prompt_name, args.label)
    if current and as_pairs(current.prompt) == as_pairs(LOCAL_MESSAGES):
        print(f"Unchanged: '{s.prompt_name}' v{current.version} ({args.label}) already matches the local prompt.")
        return

    prompt = get_langfuse().create_prompt(
        name=s.prompt_name,
        type="chat",
        prompt=LOCAL_MESSAGES,
        labels=[args.label],
        commit_message=args.message,
    )
    print(f"Created '{prompt.name}' v{prompt.version} with labels {prompt.labels}")


if __name__ == "__main__":
    main()
