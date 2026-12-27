
from src.chunker import TokenBasedChunker


class ParentChildChunker:

    def __init__(
        self,
        tokenizer,
        parent_size: int = 600,
        child_size: int = 150,
        child_overlap: int = 20
    ):

        if parent_size <= child_size:
            raise ValueError(
                "Parent size must exceed child size"
            )

        self.parent_chunker = TokenBasedChunker(
            tokenizer=tokenizer,
            chunk_size=parent_size,
            chunk_overlap=0
        )

        self.child_chunker = TokenBasedChunker(
            tokenizer=tokenizer,
            chunk_size=child_size,
            chunk_overlap=child_overlap
        )

    def chunk_documents(
        self,
        documents: list[dict]
    ) -> tuple[list[dict], list[dict]]:

        parents = []
        children = []

        for document in documents:

            source = document["source"]

            parent_texts = self.parent_chunker.split_text(
                document["content"]
            )

            for parent_index, parent_text in enumerate(
                parent_texts
            ):

                document_id = document["document_id"]
                page_number = document.get("page_number")

                parent_id = (
                    f"{document_id}:"
                    f"page:{page_number}:"
                    f"parent:{parent_index}")

                parents.append({
                    **document,
                    "parent_id": parent_id,
                    "chunk_id": parent_id,
                    "chunk_index": parent_index,
                    "content": parent_text
                })

                child_texts = self.child_chunker.split_text(
                    parent_text
                )

                for child_index, child_text in enumerate(
                    child_texts
                ):

                    child_id = (
                        f"{parent_id}:child:{child_index}"
                    )

                    children.append({
                        **document,
                        "chunk_id": child_id,
                        "parent_id": parent_id,
                        "chunk_index": child_index,
                        "content": child_text
                    })

        return parents, children



class ParentChildRetriever:

    def __init__(
        self,
        retriever,
        parents: list[dict]
    ):

        self.retriever = retriever

        self.parent_store = {
            parent["parent_id"]: parent
            for parent in parents
        }

    def search(
        self,
        query_embedding,
        top_k: int = 3,
        threshold: float = 0.4
    ) -> list[dict]:

        child_results = self.retriever.search(
            query_embedding=query_embedding,
            top_k=top_k,
            threshold=threshold
        )

        parent_results = {}

        for child in child_results:

            parent_id = child["parent_id"]

            parent = self.parent_store.get(parent_id)

            if parent is None:
                continue

            if parent_id not in parent_results:

                parent_results[parent_id] = {
                    **parent,
                    "score": child["score"],
                    "matched_child_ids": [
                        child["chunk_id"]
                    ]
                }

            else:

                result = parent_results[parent_id]

                result["score"] = max(
                    result["score"],
                    child["score"]
                )

                result["matched_child_ids"].append(
                    child["chunk_id"]
                )

        return sorted(
            parent_results.values(),
            key=lambda parent: parent["score"],
            reverse=True
        )
