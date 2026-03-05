import sys
from llm.rag import retrieve_context


def print_retrieval_results(query: str) -> None:
    print("\n[Embedding query and searching Qdrant...]\n")
    ctx = retrieve_context(query)

    section_hits = ctx["section_hits"]
    poem_hits    = ctx["poem_hits"]

    width = 70
    print("=" * width)
    print(f"  QUERY : {query}")
    print("=" * width)

    # ── Section hits ──────────────────────────────────────────────────────────
    print(f"\n[ Section Hits — {len(section_hits)} result(s) ]\n")

    if not section_hits:
        print("  No section hits above score threshold.\n")
    else:
        for i, hit in enumerate(section_hits, 1):
            p = hit.payload
            print(f"  Result {i}:")
            print(f"    Score      : {hit.score:.4f}")
            print(f"    Book       : {p.get('book_title_english')}")
            print(f"    Poem       : {p.get('poem_title_english') or p.get('poem_title_urdu', '')}")
            print(f"    Verses     : {p.get('sher_start')} – {p.get('sher_end')}")
            print(f"    Tokens     : {p.get('token_count')}")
            print(f"    Overlap    : {p.get('overlap')}")
            print()

            shers = p.get("shers", [])
            if shers:
                for sher in shers:
                    print(f"    Sher {sher['sher_index']}:")
                    if sher.get("sher_urdu"):
                        print(f"      Urdu    : {sher['sher_urdu']}")
                    if sher.get("sher_english"):
                        print(f"      English : {sher['sher_english']}")
                    if sher.get("sher_romanurdu"):
                        print(f"      Roman   : {sher['sher_romanurdu']}")
                    print()
            else:
                print("    (no sher content in payload)\n")

            print("  " + "-" * (width - 2))

    # ── Poem hits ─────────────────────────────────────────────────────────────
    print(f"\n[ Poem-Level Hits — {len(poem_hits)} result(s) ]\n")

    if not poem_hits:
        print("  No poem-level hits above score threshold.\n")
    else:
        for i, hit in enumerate(poem_hits, 1):
            p = hit.payload
            print(f"  Result {i}:")
            print(f"    Score       : {hit.score:.4f}")
            print(f"    Book        : {p.get('book_title_english')}")
            print(f"    Poem        : {p.get('poem_title_english') or p.get('poem_title_urdu', '')}")
            print(f"    Total shers : {p.get('total_shers')}")
            desc = p.get("description_english", "").strip()
            if desc:
                print(f"    Description : {desc}")
            print()
            print("  " + "-" * (width - 2))

    print("=" * width + "\n")


def main() -> None:
    print("\n[RAG Retrieval Tester]  type -1 to exit\n")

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

        print_retrieval_results(query)


if __name__ == "__main__":
    main()