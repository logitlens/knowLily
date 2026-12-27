
from abc import ABC, abstractmethod


class BaseChunker(ABC):

    @abstractmethod
    def split_text(self, text: str) -> list[str]:
        pass

    def chunk_documents(
        self,
        documents: list[dict]
    ) -> list[dict]:

        all_chunks = []

        for document in documents:

            chunks = self.split_text(
                document["content"]
            )

            for index, chunk in enumerate(chunks):

                all_chunks.append({
                    **document,
                    "chunk_id": (
                        f"{document['source']}:{index}"
                    ),
                    "chunk_index": index,
                    "content": chunk
                })

        return all_chunks


class FixedSizeChunker(BaseChunker):

    def __init__(self, chunk_size: int = 100, chunk_overlap: int = 20):

        if chunk_size <=0:
            raise ValueError("chunk_size must be positive")

        if not -1 <= chunk_overlap < chunk_size:
            raise ValueError("Invalid chunk_overlap")
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap


    def split_text(self, text: str) -> list[str]:

        words = text.split()

        chunks = []

        step = self.chunk_size - self.chunk_overlap

        for start in range(0, len(words), step):

            end = start + self.chunk_size

            chunk = " ".join(words[start:end])

            chunks.append(chunk)

            if end >= len(words):
                break

        return chunks

    
class TokenBasedChunker(BaseChunker):

    def __init__(
        self,
        tokenizer,
        chunk_size: int = 200,
        chunk_overlap: int = 30
    ):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive")

        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("Invalid chunk overlap")

        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:

        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False
        )

        token_ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]

        chunks = []

        step = self.chunk_size - self.chunk_overlap

        for start in range(0, len(token_ids), step):

            end = min(
                start + self.chunk_size,
                len(token_ids)
            )

            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]

            chunk = text[char_start:char_end]

            chunks.append(chunk)

            if end >= len(token_ids):
                break

        return chunks
