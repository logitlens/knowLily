
import numpy as np


class Retriever:

    def __init__(
        self,
        documents: list[dict[str, str]],
        embeddings: np.ndarray
    ):
        self.documents = documents
        self.embeddings = embeddings

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 2,
        threshold: float = 0.4
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not -1 <= threshold <= 1:
            raise ValueError("Invalid cosine threshold")

        scores = self.embeddings @ query_embedding

        indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for index in indices:

            score = float(scores[index])

            if score < threshold:
                continue

            results.append({
                **self.documents[index],
                "score": score
            })

        return results
