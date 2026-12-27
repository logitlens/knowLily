
from src.loader import load_documents
from src.embeddings import EmbeddingService
from src.retriever import Retriever
from src.generator import Generator
from src.chunker import FixedSizeChunker



def main():

    print("Initializing KnowLily...")

    # Indexing pipeline

    documents = load_documents("data/documents")

    if not documents:
        raise ValueError("No documents found")

    chunker = FixedSizeChunker(
        chunk_size=100,
        chunk_overlap=20
    )

    chunks = chunker.chunk_documents(documents)

    if not chunks:
        raise ValueError("No document chunks generated")

    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks generated: {len(chunks)}")

    embedding_service = EmbeddingService()

    embeddings = embedding_service.embed_documents(
        [chunk["content"] for chunk in chunks]
    )

    retriever = Retriever(chunks, embeddings)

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
