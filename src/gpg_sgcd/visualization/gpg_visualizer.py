"""Experiment 8 visualization: Grounding DINO Bounding Boxes + Topological GPG Graph."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import networkx as nx
from PIL import Image

from gpg_sgcd.graph.types import SpatialGraph
from gpg_sgcd.visualization.style import BOX_PALETTE, TOPO_EDGE_COLORS


def draw_gpg_bbox_and_topology(
    graph: SpatialGraph,
    ds_name: str,
    save_path: Path,
    node_acc: float = 0.0,
    avg_conf: float = 0.0,
) -> Path:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), dpi=200, facecolor="white")
    fig.suptitle(
        f"[{ds_name}] Grounding DINO Bounding Boxes & Geometric Partial Graph (GPG)",
        fontsize=17, fontweight="bold", y=0.98,
    )

    img = Image.open(graph.image_path).convert("RGB")
    img_w, img_h = img.size
    axes[0].imshow(img)
    axes[0].set_title(
        f"Input Image with Grounding DINO ({len(graph.nodes)} Objects | Avg Conf: {avg_conf:.2f})",
        fontsize=13, fontweight="bold", pad=10,
    )

    node_display_labels = {}
    for idx, node in enumerate(graph.nodes):
        b = node.box
        x1, y1, x2, y2 = b.x1 * img_w, b.y1 * img_h, b.x2 * img_w, b.y2 * img_h
        color = BOX_PALETTE[idx % len(BOX_PALETTE)]
        axes[0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2.8, edgecolor=color, facecolor="none"))
        disp_name = f"[{node.node_id}] {node.label}"
        node_display_labels[node.node_id] = disp_name
        axes[0].text(
            x1, max(y1 - 6, 14), f"{disp_name} ({node.score:.2f})",
            color="white", fontsize=10.5, fontweight="bold",
            bbox=dict(facecolor=color, alpha=0.88, edgecolor="none", boxstyle="round,pad=0.25"),
        )
    axes[0].axis("off")

    nx_graph = nx.DiGraph()
    for node in graph.nodes:
        nx_graph.add_node(node.node_id, label=node_display_labels[node.node_id])

    dir_map = {(e.src, e.dst): e.relation for e in graph.dir_edges}
    drawn_edges = []
    for edge in graph.topo_edges:
        if edge.relation in {"overlap", "disjoint"} and edge.src > edge.dst:
            continue
        label = f"disjoint ({dir_map[(edge.src, edge.dst)]})" if (edge.relation == "disjoint" and (edge.src, edge.dst) in dir_map) else edge.relation
        drawn_edges.append((edge.src, edge.dst, label, edge.relation))

    for src, dst, disp_label, rel_type in drawn_edges:
        nx_graph.add_edge(src, dst, label=disp_label, rel_type=rel_type)

    pos = nx.circular_layout(nx_graph)
    node_colors = [BOX_PALETTE[i % len(BOX_PALETTE)] for i in nx_graph.nodes()]
    nx.draw_networkx_nodes(nx_graph, pos, ax=axes[1], node_color=node_colors, node_size=3600, edgecolors="black", linewidths=1.8, alpha=0.92)
    nx.draw_networkx_labels(nx_graph, pos, ax=axes[1], labels=node_display_labels, font_size=10.5, font_weight="bold", font_color="white")

    for u, v, data in nx_graph.edges(data=True):
        r_type = data["rel_type"]
        nx.draw_networkx_edges(
            nx_graph, pos, edgelist=[(u, v)], ax=axes[1],
            edge_color=TOPO_EDGE_COLORS.get(r_type, "#7f8c8d"),
            style="dashed" if r_type == "disjoint" else "solid",
            width=2.4, arrowsize=20,
            connectionstyle=f"arc3,rad={0.22 if nx_graph.has_edge(v, u) else 0.10}",
            min_source_margin=30, min_target_margin=30,
        )

    nx.draw_networkx_edge_labels(
        nx_graph, pos, ax=axes[1], edge_labels=nx.get_edge_attributes(nx_graph, "label"),
        font_size=9.5, font_weight="bold", label_pos=0.32,
        bbox=dict(facecolor="white", alpha=0.92, edgecolor="#bdc3c7", boxstyle="round,pad=0.2"),
    )

    legend_handles = [
        patches.Patch(color=TOPO_EDGE_COLORS["inside"], label="Inside / Containing (Topological)"),
        patches.Patch(color=TOPO_EDGE_COLORS["overlap"], label="Overlap (Topological)"),
        patches.Patch(color=TOPO_EDGE_COLORS["disjoint"], label="Disjoint + Directional (Dashed)"),
    ]
    axes[1].legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=10, frameon=True)
    axes[1].set_title(
        f"Extracted GPG ({len(graph.nodes)} Nodes, {len(drawn_edges)} Topo Edges | Node Acc: {node_acc*100:.0f}%)",
        fontsize=13, fontweight="bold", pad=10,
    )
    axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return save_path
