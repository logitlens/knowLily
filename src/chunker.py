import re 
import numpy as np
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

            document_id = document["document_id"]

            page_number = document.get("page_number")

            chunks = self.split_text(
                document["content"]
            )

            for index, chunk in enumerate(chunks):

                chunk_id = (
                    f"{document_id}:"
                    f"page:{page_number}:"
                    f"chunk:{index}"
                )

                all_chunks.append({
                    **document,
                    "chunk_id": chunk_id,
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


class RecursiveChunker(BaseChunker):

    def __init__(
        self,
        tokenizer,
        chunk_size: int = 200
    ):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive")

        self.tokenizer = tokenizer
        self.chunk_size = chunk_size

        self.separators = [
            "\n\n",
            "\n",
            " ",
            ""
        ]

    def _length(self, text: str) -> int:

        return len(
            self.tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
                verbose=False
            )
        )

    def split_text(self, text: str) -> list[str]:

        return self._split(
            text,
            self.separators
        )

    def _split(
        self,
        text: str,
        separators: list[str]
    ) -> list[str]:

        if not text.strip():
            return []

        if self._length(text) <= self.chunk_size:
            return [text]

        separator = separators[0]

        if separator == "":

            fallback = TokenBasedChunker(
                tokenizer=self.tokenizer,
                chunk_size=self.chunk_size,
                chunk_overlap=0
            )

            return fallback.split_text(text)

        parts = text.split(separator)

        chunks = []
        current_chunk = ""

        for part in parts:

            if not part.strip():
                continue

            if self._length(part) > self.chunk_size:

                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""

                chunks.extend(
                    self._split(
                        part,
                        separators[1:]
                    )
                )

                continue

            candidate = (
                current_chunk + separator + part
                if current_chunk
                else part
            )

            if self._length(candidate) <= self.chunk_size:

                current_chunk = candidate

            else:

                if current_chunk:
                    chunks.append(current_chunk)

                current_chunk = part

        if current_chunk:
            chunks.append(current_chunk)

        return chunks


class SemanticChunker(BaseChunker):

    def __init__(
        self,
        embedding_service,
        similarity_threshold: float = 0.5,
        chunk_size: int = 200
    ):

        if not -1 <= similarity_threshold <= 1:
            raise ValueError("Invalid similarity threshold")

        if chunk_size <= 0:
            raise ValueError("Invalid chunk size")

        self.embedding_service = embedding_service

        self.tokenizer = embedding_service.model.tokenizer

        self.similarity_threshold = similarity_threshold

        self.chunk_size = chunk_size

    def _split_sentences(
        self,
        text: str
    ) -> list[str]:

        sentences = re.split(
            r"(?<=[.!?])\s+|\n{2,}",
            text.strip()
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    def _token_count(self, text: str) -> int:

        return len(
            self.tokenizer.encode(
                text,
                add_special_tokens=False,
                truncation=False,
                verbose=False
            )
        )

    def split_text(self, text: str) -> list[str]:

        sentences = self._split_sentences(text)

        if not sentences:
            return []

        fallback = TokenBasedChunker(
            tokenizer=self.tokenizer,
            chunk_size=self.chunk_size,
            chunk_overlap=0
        )

        segments = []

        for sentence in sentences:

            if self._token_count(sentence) > self.chunk_size:

                segments.extend(
                    fallback.split_text(sentence)
                )

            else:
                segments.append(sentence)

        embeddings = self.embedding_service.embed_documents(
            segments
        )

        similarities = np.sum(
            embeddings[:-1] * embeddings[1:],
            axis=1
        )

        chunks = []

        current_chunk = segments[0]

        for index in range(1, len(segments)):

            similarity = similarities[index - 1]

            candidate = (
                current_chunk + " " + segments[index]
            )

            semantic_break = (
                similarity < self.similarity_threshold
            )

            size_exceeded = (
                self._token_count(candidate)
                > self.chunk_size
            )

            if semantic_break or size_exceeded:

                chunks.append(current_chunk)

                current_chunk = segments[index]

            else:

                current_chunk = candidate

        chunks.append(current_chunk)

        return chunks
