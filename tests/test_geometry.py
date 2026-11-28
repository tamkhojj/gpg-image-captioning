from gpg_sgcd.config.schema import GeometryConfig
from gpg_sgcd.graph.geometry import compute_pair_relations, cxcywh_to_xyxy
from gpg_sgcd.graph.types import BoundingBox


def test_cxcywh_to_xyxy():
    box = cxcywh_to_xyxy(0.5, 0.5, 0.4, 0.2)
    assert abs(box.x1 - 0.3) < 1e-6 and abs(box.y2 - 0.6) < 1e-6


def test_topological_and_directional():
    cfg = GeometryConfig()
    small, large = BoundingBox(0.3, 0.3, 0.5, 0.5), BoundingBox(0.1, 0.1, 0.9, 0.9)
    t_in, _ = compute_pair_relations(0, small, 1, large, cfg)
    t_con, _ = compute_pair_relations(1, large, 0, small, cfg)
    assert [e.relation for e in t_in] == ["inside"]
    assert [e.relation for e in t_con] == ["containing"]
