"""有向拓扑：建边、度数与 DAG 校验。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DirectedEdge:
    source: int
    target: int
    kind: str = "correction"
    group_source: int | None = None
    group_target: int | None = None


@dataclass
class DirectedGraph:
    edges: list[DirectedEdge] = field(default_factory=list)

    def add_edge(self, edge: DirectedEdge) -> None:
        if edge.source == edge.target:
            raise ValueError("self-loop is not allowed")
        self.edges.append(edge)

    def nodes(self) -> set[int]:
        found: set[int] = set()
        for edge in self.edges:
            found.add(edge.source)
            found.add(edge.target)
        return found

    def successors(self, node: int) -> list[int]:
        return [edge.target for edge in self.edges if edge.source == node]

    def predecessors(self, node: int) -> list[int]:
        return [edge.source for edge in self.edges if edge.target == node]

    def out_degree(self, node: int) -> int:
        return len(self.successors(node))

    def in_degree(self, node: int) -> int:
        return len(self.predecessors(node))

    def is_dag(self) -> bool:
        indegree: dict[int, int] = {node: 0 for node in self.nodes()}
        succ: dict[int, list[int]] = {node: [] for node in indegree}
        for edge in self.edges:
            indegree.setdefault(edge.source, 0)
            indegree.setdefault(edge.target, 0)
            succ.setdefault(edge.source, []).append(edge.target)
            indegree[edge.target] += 1
        queue = [node for node, degree in indegree.items() if degree == 0]
        seen = 0
        while queue:
            node = queue.pop()
            seen += 1
            for nxt in succ.get(node, []):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        return seen == len(indegree)

    def assert_dag(self) -> None:
        if not self.is_dag():
            raise ValueError("directed graph contains a cycle")

    def sources(self) -> list[int]:
        return sorted(
            node
            for node in self.nodes()
            if self.in_degree(node) == 0 and self.out_degree(node) > 0
        )

    def assert_star_from(self, source: int) -> None:
        """胜方扇出星型：全部有向边从唯一源点指向落败节点。"""
        self.assert_dag()
        for edge in self.edges:
            if edge.source != source:
                raise ValueError("edge does not fan out from the winner")
            if edge.target == source:
                raise ValueError("winner must not receive a correction edge")
