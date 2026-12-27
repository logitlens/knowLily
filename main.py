
from src import embeddings
from src.loader import load_documents
from src.embeddings import EmbeddingService
from src.retriever import Retriever
from src.generator import Generator
from src.chunker import FixedSizeChunker, TokenBasedChunker



def main():

    print("Initializing KnowLily...")

    # Indexing pipeline

    documents = load_documents("data/documents")

    if not documents:
        raise ValueError("No documents found")

    embedding_service = EmbeddingService()

    model = embedding_service.model
    tokenizer = model.tokenizer

    special_tokens =tokenizer.num_special_tokens_to_add(pair=False)

    max_content_tokens= (model.max_seq_length - special_tokens)

    chunk_size = min(200, max_content_tokens)

    chunker = TokenBasedChunker(
        tokenizer=tokenizer, 
        chunk_size=chunk_size,
        chunk_overlap=min(30, chunk_size -1)
    )

    chunks = chunker.chunk_documents(documents)

    if not chunks: 
        raise ValueError("No chunks created from documents ")


    for chunk in chunks:

        token_count = len(
            tokenizer.encode(
                chunk["content"],
                add_special_tokens=True
            )
        )

    if token_count > model.max_seq_length:
        raise ValueError(
            f"Chunk exceeds model limit: "
            f"{chunk['chunk_id']}"
        )

    embeddings = embedding_service.embed_documents(
    [chunk["content"] for chunk in chunks])
 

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
