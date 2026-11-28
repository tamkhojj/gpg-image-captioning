from gpg_sgcd.evaluation.graph_metrics import compute_graph_accuracy_and_coverage
from gpg_sgcd.evaluation.spatial_metrics import compute_spatial_lexical_metrics
from gpg_sgcd.graph.types import BoundingBox, GraphEdge, GraphNode, RelationCategory, SpatialGraph


def test_spatial_and_graph_metrics():
    hyps = {"1.jpg": ["A cup on a table left of a laptop."]}
    refs = {"1.jpg": ["A mug sits on a wooden table near a laptop."]}
    res = compute_spatial_lexical_metrics(hyps, refs)
    assert res["Spatial F1-Score"] == 50.0

    g = SpatialGraph(
        image_path="1.jpg",
        nodes=[GraphNode(0, "cup", 0.9, BoundingBox(0.1, 0.1, 0.4, 0.4)), GraphNode(1, "table", 0.85, BoundingBox(0.0, 0.0, 0.9, 0.9))],
        topo_edges=[GraphEdge(0, "inside", 1, RelationCategory.TOPOLOGICAL)],
        dir_edges=[GraphEdge(0, "above", 1, RelationCategory.DIRECTIONAL)],
    )
    acc, cov = compute_graph_accuracy_and_coverage([g], [["A cup in a box on a table."]])
    assert acc["GPG Node Accuracy (%)"] == 100.0
    assert cov["Graph Density / Coverage (%)"] == 100.0
