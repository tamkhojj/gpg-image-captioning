"""Experiments 6 & 7: GPG Structural Accuracy (Node/Edge) & Graph Coverage Statistics."""

from __future__ import annotations

import re
from typing import Dict, Sequence, Tuple

from gpg_sgcd.graph.types import SpatialGraph
from gpg_sgcd.graph.vocabulary import SPATIAL_SYNONYMS


def score_single_graph_against_gt(
    graph: SpatialGraph,
    gt_captions: Sequence[str],
) -> Tuple[float, float]:
    gt_text = " ".join(gt_captions).lower()
    node_map = {n.node_id: n.label.lower() for n in graph.nodes}
    node_hits = sum(1 for n in graph.nodes if n.label.lower() in gt_text)
    node_acc = node_hits / len(graph.nodes) if graph.nodes else 0.0

    edge_hits = 0
    for edge in graph.all_edges:
        synonyms = SPATIAL_SYNONYMS.get(edge.relation, [edge.relation])
        rel_hit = any(re.search(rf"\b{re.escape(w)}\b", gt_text) for w in synonyms)
        ent_hit = (node_map.get(edge.src, "") in gt_text) or (node_map.get(edge.dst, "") in gt_text)
        if rel_hit and ent_hit:
            edge_hits += 1

    edge_acc = edge_hits / len(graph.all_edges) if graph.all_edges else 0.0
    return node_acc, edge_acc


def compute_graph_accuracy_and_coverage(
    graphs: Sequence[SpatialGraph],
    references_list: Sequence[Sequence[str]],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    total_nodes, matched_nodes = 0, 0
    total_edges, matched_edges = 0, 0
    total_topo_edges, total_dir_edges = 0, 0
    non_empty_graphs = 0

    for graph, refs in zip(graphs, references_list):
        gt_text = " ".join(refs).lower()
        node_map = {n.node_id: n.label.lower() for n in graph.nodes}

        total_nodes += len(graph.nodes)
        total_edges += len(graph.all_edges)
        total_topo_edges += len(graph.topo_edges)
        total_dir_edges += len(graph.dir_edges)
        if graph.all_edges:
            non_empty_graphs += 1

        for node in graph.nodes:
            if node.label.lower() in gt_text:
                matched_nodes += 1

        for edge in graph.all_edges:
            synonyms = SPATIAL_SYNONYMS.get(edge.relation, [edge.relation])
            rel_hit = any(re.search(rf"\b{re.escape(w)}\b", gt_text) for w in synonyms)
            ent_hit = (node_map.get(edge.src, "") in gt_text) or (node_map.get(edge.dst, "") in gt_text)
            if rel_hit and ent_hit:
                matched_edges += 1

    num_images = max(len(graphs), 1)
    node_acc = (matched_nodes / total_nodes * 100.0) if total_nodes > 0 else 0.0
    edge_acc = (matched_edges / total_edges * 100.0) if total_edges > 0 else 0.0
    coverage = non_empty_graphs / num_images * 100.0
    topo_ratio = (total_topo_edges / total_edges * 100.0) if total_edges > 0 else 0.0
    dir_ratio = (total_dir_edges / total_edges * 100.0) if total_edges > 0 else 0.0

    return (
        {"GPG Node Accuracy (%)": round(node_acc, 2), "GPG Edge Accuracy (%)": round(edge_acc, 2)},
        {
            "Avg Nodes/Image": round(total_nodes / num_images, 2),
            "Avg Edges/Image": round(total_edges / num_images, 2),
            "Graph Density / Coverage (%)": round(coverage, 2),
            "Topological Edges (%)": round(topo_ratio, 2),
            "Directional Edges (%)": round(dir_ratio, 2),
        },
    )
