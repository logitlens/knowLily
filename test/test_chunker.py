from src.chunker import FixedSizeChunker


chunker = FixedSizeChunker(
    chunk_size=5,
    chunk_overlap=2
)

text = (
    "The Agent Gateway validates access tokens "
    "before processing incoming requests"
)

chunks = chunker.split_text(text)

for index, chunk in enumerate(chunks):

    print(f"Chunk {index + 1}: {chunk}")
