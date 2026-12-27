
class NeighborExpander:

    def __init__(
        self,
        chunks: list[dict],
        window_size: int = 1
    ):

        if window_size < 0:
            raise ValueError("Invalid window size")

        self.window_size = window_size

        self.chunk_lookup = {
            (
                chunk["source"],
                chunk["chunk_index"]
            ): chunk
            for chunk in chunks
        }

    def expand(
        self,
        results: list[dict]
    ) -> list[dict]:

        expanded = {}

        for result in results:

            source = result["source"]

            index = result["chunk_index"]

            for neighbor_index in range(
                index - self.window_size,
                index + self.window_size + 1
            ):

                neighbor = self.chunk_lookup.get(
                    (source, neighbor_index)
                )

                if neighbor is None:
                    continue

                chunk_id = neighbor["chunk_id"]

                expanded[chunk_id] = {
                    **neighbor,
                    "retrieval_type": "neighbor"
                }

        # Preserve the original semantic matches
        for result in results:

            expanded[result["chunk_id"]] = {
                **result,
                "retrieval_type": "semantic"
            }

        return sorted(
            expanded.values(),
            key=lambda chunk: (
                chunk["source"],
                chunk["chunk_index"]
            )
        )
