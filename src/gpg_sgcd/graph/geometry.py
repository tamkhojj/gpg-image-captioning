"""2D bounding-box geometry for extracting Topological and Directional GPG edges."""

from __future__ import annotations

from typing import List, Tuple

from gpg_sgcd.config.schema import GeometryConfig
from gpg_sgcd.graph.types import BoundingBox, GraphEdge, RelationCategory


def cxcywh_to_xyxy(cx: float, cy: float, w: float, h: float) -> BoundingBox:
    return BoundingBox(
        x1=float(max(0.0, cx - w / 2.0)),
        y1=float(max(0.0, cy - h / 2.0)),
        x2=float(min(1.0, cx + w / 2.0)),
        y2=float(min(1.0, cy + h / 2.0)),
    )


def compute_intersection_metrics(b_i: BoundingBox, b_j: BoundingBox) -> Tuple[float, float, float, float]:
    inter_x1, inter_y1 = max(b_i.x1, b_j.x1), max(b_i.y1, b_j.y1)
    inter_x2, inter_y2 = min(b_i.x2, b_j.x2), min(b_i.y2, b_j.y2)
    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    ioa_i = inter_area / b_i.area
    ioa_j = inter_area / b_j.area
    union_area = b_i.area + b_j.area - inter_area
    iou = inter_area / union_area if union_area > 0.0 else 0.0
    return inter_area, ioa_i, ioa_j, iou


def compute_pair_relations(
    i: int,
    b_i: BoundingBox,
    j: int,
    b_j: BoundingBox,
    geom_cfg: GeometryConfig,
) -> Tuple[List[GraphEdge], List[GraphEdge]]:
    topo_edges: List[GraphEdge] = []
    dir_edges: List[GraphEdge] = []
    inter_area, ioa_i, ioa_j, iou = compute_intersection_metrics(b_i, b_j)

    if ioa_i >= geom_cfg.ioa_containment_threshold and b_i.area < b_j.area:
        topo_edges.append(GraphEdge(i, "inside", j, RelationCategory.TOPOLOGICAL))
    elif ioa_j >= geom_cfg.ioa_containment_threshold and b_i.area > b_j.area:
        topo_edges.append(GraphEdge(i, "containing", j, RelationCategory.TOPOLOGICAL))
    elif iou >= geom_cfg.iou_overlap_threshold:
        topo_edges.append(GraphEdge(i, "overlap", j, RelationCategory.TOPOLOGICAL))
    elif inter_area == 0.0:
        topo_edges.append(GraphEdge(i, "disjoint", j, RelationCategory.TOPOLOGICAL))

    if (
        ioa_i < geom_cfg.ioa_containment_threshold
        and ioa_j < geom_cfg.ioa_containment_threshold
        and iou < geom_cfg.iou_directional_max
    ):
        x_c_i, y_c_i = b_i.centroid
        x_c_j, y_c_j = b_j.centroid
        norm_dx = (x_c_j - x_c_i) / ((b_i.width + b_j.width) / 2.0)
        norm_dy = (y_c_j - y_c_i) / ((b_i.height + b_j.height) / 2.0)
        delta = geom_cfg.dominant_axis_delta
        if abs(norm_dx) > abs(norm_dy):
            if norm_dx > delta:
                dir_edges.append(GraphEdge(i, "left", j, RelationCategory.DIRECTIONAL))
            elif norm_dx < -delta:
                dir_edges.append(GraphEdge(i, "right", j, RelationCategory.DIRECTIONAL))
        else:
            if norm_dy > delta:
                dir_edges.append(GraphEdge(i, "above", j, RelationCategory.DIRECTIONAL))
            elif norm_dy < -delta:
                dir_edges.append(GraphEdge(i, "below", j, RelationCategory.DIRECTIONAL))

    return topo_edges, dir_edges
