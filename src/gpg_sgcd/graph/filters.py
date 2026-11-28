"""Edge filtering modes supporting Deep Ablation Study (E1 -> E4)."""

from __future__ import annotations

from typing import List

from gpg_sgcd.graph.types import GraphEdge, SpatialGraph

VALID_MODES = {"E1", "E2", "E3", "E4"}


def filter_edges_by_mode(graph: SpatialGraph, mode: str = "E4") -> List[GraphEdge]:
    mode_upper = mode.upper()
    if mode_upper not in VALID_MODES:
        raise ValueError(f"Unknown edge_filter_mode '{mode}'. Expected one of {sorted(VALID_MODES)}.")
    if mode_upper == "E1":
        return []
    if mode_upper == "E2":
        return list(graph.dir_edges)
    if mode_upper == "E3":
        return list(graph.topo_edges)
    return list(graph.all_edges)
