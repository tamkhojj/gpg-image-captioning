import pytest
from gpg_sgcd.graph.filters import filter_edges_by_mode
from gpg_sgcd.graph.types import GraphEdge, RelationCategory, SpatialGraph


def test_filter_modes():
    g = SpatialGraph(
        image_path="dummy.jpg",
        topo_edges=[GraphEdge(0, "inside", 1, RelationCategory.TOPOLOGICAL)],
        dir_edges=[GraphEdge(0, "left", 2, RelationCategory.DIRECTIONAL)],
    )
    assert len(filter_edges_by_mode(g, "E1")) == 0
    assert [e.relation for e in filter_edges_by_mode(g, "E2")] == ["left"]
    assert [e.relation for e in filter_edges_by_mode(g, "E3")] == ["inside"]
    assert len(filter_edges_by_mode(g, "E4")) == 2
    with pytest.raises(ValueError):
        filter_edges_by_mode(g, "INVALID")
