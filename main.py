
from src.loader import load_documents
from src.embeddings import EmbeddingService
from src.retriever import Retriever
from src.generator import Generator


def main():

    print("Initializing KnowLily...")

    # Indexing pipeline

    documents = load_documents("data/documents")

    if not documents:
        raise ValueError("No documents found")

    embedding_service = EmbeddingService()

    embeddings = embedding_service.embed_documents(
        [doc["content"] for doc in documents]
    )

    retriever = Retriever(documents, embeddings)

    generator = Generator()

    print("KnowLily is ready!")

    # Retrieval and generation pipeline

    while True:

        query = input("\nAsk KnowLily: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        query_embedding = embedding_service.embed_query(
            query
        )

        results = retriever.search(
            query_embedding,
            top_k=2,
            threshold=0.4
        )

        answer = generator.generate(
            query=query,
            documents=results
        )

        print(f"\nAnswer:\n{answer}")

        if results:

            print("\nRetrieved sources:")

            for index, result in enumerate(
                results, start=1
            ):
                print(
                    f"[{index}] {result['source']} "
                    f"(Score: {result['score']:.4f})"
                )


if __name__ == "__main__":
    main()
