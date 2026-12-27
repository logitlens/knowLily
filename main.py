
from src import embeddings
from src.loader import load_documents
from src.embeddings import EmbeddingService
from src.retriever import Retriever
from src.generator import Generator
from src.chunker import FixedSizeChunker, SemanticChunker, TokenBasedChunker
from src.context_expander import NeighborExpander



def main():

    print("Initializing KnowLily...")

    # Indexing pipeline

    documents = load_documents("data/documents")

    if not documents:
        raise ValueError("No documents found")

    embedding_service = EmbeddingService()

    chunker = SemanticChunker(
        embedding_service=embedding_service,
        similarity_threshold=0.5,
        chunk_size=200
    )

    chunks = chunker.chunk_documents(documents)

    embeddings = embedding_service.embed_documents(
        [chunk["content"] for chunk in chunks]
    )

    retriever = Retriever(chunks, embeddings)

    expander = NeighborExpander(
    chunks=chunks,
    window_size=1)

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

        expanded_results = expander.expand(results)

        answer = generator.generate(
            query=query,
            documents=expanded_results
        )

        print(f"\nAnswer:\n{answer}")

        if results:

            print("\nRetrieved sources:")

            for index, result in enumerate(
                expanded_results,
                start=1
            ):

                print(
                    f"[{index}] "
                    f"{result['chunk_id']} "
                    f"({result['retrieval_type']})"
                )


if __name__ == "__main__":
    main()
