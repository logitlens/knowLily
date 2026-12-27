
from sentence_transformers import SentenceTransformer

from src.chunker import (
    FixedSizeChunker,
    TokenBasedChunker,
    RecursiveChunker
)


model = SentenceTransformer("all-MiniLM-L6-v2")

tokenizer = model.tokenizer

text = """
Authentication verifies the identity of a user.
The Agent Gateway validates OAuth2 access tokens
before processing incoming requests.

Authorization determines which resources a user
can access. Access control lists define the
permissions associated with each identity.

Deployment is managed using Kubernetes.
Docker containers package applications and
their dependencies for consistent deployment.
"""

strategies = {
    "Fixed-size": FixedSizeChunker(
        chunk_size=20,
        chunk_overlap=0
    ),
    "Token-based": TokenBasedChunker(
        tokenizer=tokenizer,
        chunk_size=25,
        chunk_overlap=0
    ),
    "Recursive": RecursiveChunker(
        tokenizer=tokenizer,
        chunk_size=25
    )
}

for name, chunker in strategies.items():

    print(f"\n{'=' * 50}")
    print(name)
    print("=" * 50)

    chunks = chunker.split_text(text)

    print(f"Total chunks: {len(chunks)}")

    for index, chunk in enumerate(chunks):

        token_count = len(
            tokenizer.encode(
                chunk,
                add_special_tokens=False
            )
        )

        print(f"\nChunk {index + 1}")
        print(f"Tokens: {token_count}")
        print(chunk)
