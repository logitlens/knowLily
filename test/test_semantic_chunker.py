
from src.embeddings import EmbeddingService
from src.chunker import SemanticChunker


embedding_service = EmbeddingService()

chunker = SemanticChunker(
    embedding_service=embedding_service,
    similarity_threshold=0.5,
    chunk_size=200
)

text = """
The Agent Gateway validates OAuth2 access tokens.
Access tokens authenticate incoming requests.
Expired access tokens are rejected.

Kubernetes manages application deployment.
Docker containers package application dependencies.
Containers can be scaled across multiple nodes.

PostgreSQL stores application data.
Database transactions maintain data consistency.
Indexes improve database query performance.
"""

chunks = chunker.split_text(text)

for index, chunk in enumerate(chunks):

    print(f"\nChunk {index + 1}")
    print("-" * 40)
    print(chunk)
