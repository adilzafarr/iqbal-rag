import sys
from llm.rag import build_rag_prompt


def print_full_prompt(query: str) -> None:
    print("\n[Embedding query, retrieving context, building prompt...]\n")
    prompt = build_rag_prompt(query)

    width = 70
    print("=" * width)
    print(f"  QUERY : {query}")
    print("=" * width)
    print()
    print(prompt)
    print("=" * width + "\n")


def main() -> None:
    print("\n[RAG Prompt Tester]  type -1 to exit\n")

    while True:
        try:
            query = input("Enter query: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if query == "-1":
            print("Goodbye.")
            break

        if not query:
            print("  (empty query — try again)\n")
            continue

        print_full_prompt(query)


if __name__ == "__main__":
    main()