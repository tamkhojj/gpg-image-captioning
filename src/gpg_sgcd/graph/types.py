"""Core data structures representing Geometric Partial Graphs (GPG)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Set, Tuple


class RelationCategory(str, Enum):
    TOPOLOGICAL = "topological"
    DIRECTIONAL = "directional"


@dataclass(frozen=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(self.x2 - self.x1, 1e-6)

    @property
    def height(self) -> float:
        return max(self.y2 - self.y1, 1e-6)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def centroid(self) -> Tuple[float, float]:
        return (self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0

    def as_list(self) -> List[float]:
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass(frozen=True)
class GraphNode:
    node_id: int
    label: str
    score: float
    box: BoundingBox


@dataclass(frozen=True)
class GraphEdge:
    src: int
    relation: str
    dst: int
    category: RelationCategory


@dataclass
class SpatialGraph:
    image_path: str
    nodes: List[GraphNode] = field(default_factory=list)
    topo_edges: List[GraphEdge] = field(default_factory=list)
    dir_edges: List[GraphEdge] = field(default_factory=list)

    @property
    def all_edges(self) -> List[GraphEdge]:
        return self.topo_edges + self.dir_edges

    @property
    def valid_spatial_words(self) -> Set[str]:
        return {e.relation for e in self.all_edges}

    @property
    def topo_relation_types(self) -> Set[str]:
        return {e.relation for e in self.topo_edges}

    def to_spatial_text(self) -> str:
        if not self.all_edges:
            return "No specific spatial relations."
        node_map = {n.node_id: n.label for n in self.nodes}
        statements = sorted({
            f"[{node_map[e.src]}] is {e.relation} [{node_map[e.dst]}]"
            for e in self.all_edges
        })
        return ". ".join(statements)
