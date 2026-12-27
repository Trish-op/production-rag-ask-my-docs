from src.rag_pipeline import RAGPipeline


def main() -> None:
    pipeline = RAGPipeline(prompt_version="v1")
    print(f"Ask My Docs (Phase 2 | prompt={pipeline.config['version']}) - type 'exit' to quit.\n")

    while True:
        question = input("Question: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break

        output = pipeline.ask(question)

        print(f"\nAnswer:\n{output['answer']}")
        print(f"Abstained: {output['abstained']}")
        if output["abstention_reason"]:
            print(f"Reason: {output['abstention_reason']}")
        print(f"Verified Citations: {output['citations']}")

        print("Retrieved Chunks:")
        for doc, score in output["retrieved"]:
            src = doc.metadata.get("source")
            page = doc.metadata.get("page")
            cid = doc.metadata.get("chunk_id")
            print(f"  - [score={score:.4f}] {src} (Page {page}, Chunk {cid})")
        print()


if __name__ == "__main__":
    main()