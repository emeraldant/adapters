"""Recompute every GraphWalks reference answer from the graph in its prompt.

    python check_references.py data/graphwalks_128k_and_shorter.parquet

``parents``: the nodes with an edge to the given node, without the node itself.
``bfs``: the nodes a breadth-first search first reaches at exactly the given
depth. Prints the number of agreeing questions and exits with 1 if any differs.
"""

import re
import sys
from collections import defaultdict

import pyarrow.parquet as pq

HEADER, OPERATION = "The graph has the following edges:\n", "\nOperation:\n"


def solve(prompt: str) -> set[str]:
    end = prompt.rindex(OPERATION)
    start = prompt.rindex(HEADER, 0, end) + len(HEADER)
    edges = [
        line.split(" -> ") for line in prompt[start:end].split("\n") if " -> " in line
    ]
    operation = prompt[end + len(OPERATION) :].split("\n")[0]
    (node,) = re.findall(r"\b[0-9a-f]{10}\b", operation)
    if operation.startswith("Find the parents"):
        return {source for source, target in edges if target == node} - {node}
    targets = defaultdict(set)
    for source, target in edges:
        targets[source].add(target)
    seen, frontier = {node}, {node}
    for _ in range(int(re.search(r"depth (\d+)", operation).group(1))):
        frontier = {t for source in frontier for t in targets[source]} - seen
        seen |= frontier
    return frontier


def main() -> int:
    total, different = 0, []
    for batch in pq.ParquetFile(sys.argv[1]).iter_batches(batch_size=8):
        for row in batch.to_pylist():
            if solve(row["prompt"]) != set(row["answer_nodes"]):
                different.append(total)
            total += 1
    print(f"{total - len(different)} of {total} reference answers agree")
    if different:
        print("different rows:", different)
    return bool(different)


if __name__ == "__main__":
    sys.exit(main())
