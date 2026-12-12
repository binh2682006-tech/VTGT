"""Unified VTGTModel supporting full VTGT and all 4 paper ablation axes (Tables 3-7)."""
from __future__ import annotations

import torch
import torch.nn as nn

from vtgt.config import VTGTConfig
from vtgt.data.feature_store import PaddedGraphBatch
from vtgt.models.graph_transform import build_similarity_adjacency
from vtgt.models.local_encoder import TripletLocalEncoder
from vtgt.models.masked_gat import HierarchicalMaskedGAT
from vtgt.models.pooling import GraphPooler


def _gather_object_tensors(obj_tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    # obj_tensor: [B, V, D], indices: [B, T] -> [B, T, D]
    idx = indices.unsqueeze(-1).expand(-1, -1, obj_tensor.shape[-1])
    return torch.gather(obj_tensor, dim=1, index=idx)


def _box_areas(boxes_norm: torch.Tensor) -> torch.Tensor:
    # boxes_norm: [..., 4] -> [...]
    w = (boxes_norm[..., 2] - boxes_norm[..., 0]).clamp(min=0.0)
    h = (boxes_norm[..., 3] - boxes_norm[..., 1]).clamp(min=0.0)
    return w * h


def _triplet_union_areas(obj_bboxes_norm: torch.Tensor, triplet_obj_indices: torch.Tensor) -> torch.Tensor:
    s_boxes = _gather_object_tensors(obj_bboxes_norm, triplet_obj_indices[..., 0])
    o_boxes = _gather_object_tensors(obj_bboxes_norm, triplet_obj_indices[..., 1])
    ux1 = torch.minimum(s_boxes[..., 0], o_boxes[..., 0])
    uy1 = torch.minimum(s_boxes[..., 1], o_boxes[..., 1])
    ux2 = torch.maximum(s_boxes[..., 2], o_boxes[..., 2])
    uy2 = torch.maximum(s_boxes[..., 3], o_boxes[..., 3])
    return (ux2 - ux1).clamp(min=0.0) * (uy2 - uy1).clamp(min=0.0)


def _build_object_scene_graph_adj(
    triplet_obj_indices: torch.Tensor,
    triplet_mask: torch.Tensor,
    obj_mask: torch.Tensor,
    directed: bool = False,
) -> torch.Tensor:
    bsz, v_max = obj_mask.shape
    adj = torch.zeros(bsz, v_max, v_max, dtype=torch.bool, device=obj_mask.device)
    for b in range(bsz):
        valid_v = torch.nonzero(obj_mask[b], as_tuple=False).squeeze(-1)
        if valid_v.numel() > 0:
            adj[b, valid_v, valid_v] = True
        valid_t = torch.nonzero(triplet_mask[b], as_tuple=False).squeeze(-1)
        if valid_t.numel() > 0:
            s_idx = triplet_obj_indices[b, valid_t, 0]
            o_idx = triplet_obj_indices[b, valid_t, 1]
            adj[b, s_idx, o_idx] = True
            if not directed:
                adj[b, o_idx, s_idx] = True
    return adj


class VTGTModel(nn.Module):
    """End-to-end VTGT neural model returning L2-normalized scene graph embeddings z [B, 64] and beta."""

    def __init__(self, cfg: VTGTConfig, d_img: int, d_txt: int, d_global: int = 0):
        super().__init__()
        self.cfg = cfg
        self.d_img = d_img
        self.d_txt = d_txt
        self.d_global = d_global

        if not cfg.use_graph_transform:
            # Table 3 ablation: VTGT w/o graph transformation (GAT directly on object scene graph)
            self.obj_proj = nn.Linear(d_img, cfg.d_local)
            gat_in_dim = cfg.d_local
        else:
            if cfg.feature_mode in {"full", "local_only"}:
                self.local_encoder = TripletLocalEncoder(d_img, d_txt, cfg.d_local, cfg.local_encoder_type)
            if cfg.feature_mode in {"full", "global_only"}:
                if d_global <= 0:
                    raise ValueError(f"feature_mode={cfg.feature_mode!r} requires d_global > 0")
                self.global_proj = nn.Linear(d_global, cfg.d_global_proj)
            gat_in_dim = (cfg.d_local if cfg.feature_mode in {"full", "local_only"} else 0) + (
                cfg.d_global_proj if cfg.feature_mode in {"full", "global_only"} else 0
            )

        self.gat = HierarchicalMaskedGAT(gat_in_dim, cfg.gat_hidden_dim, cfg.gat_out_dim, cfg.num_heads)
        self.pooler = GraphPooler(cfg.gat_out_dim, cfg.pooling_type)

    def forward(self, batch: PaddedGraphBatch) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.cfg.use_graph_transform:
            node_x = self.obj_proj(batch.obj_features)
            adj = _build_object_scene_graph_adj(
                batch.triplet_obj_indices, batch.triplet_mask, batch.obj_mask, directed=self.cfg.directed_scene_graph
            )
            h = self.gat(node_x, adj, batch.obj_mask)
            areas = _box_areas(batch.obj_bboxes_norm) if self.cfg.pooling_type == "bbox" else None
            return self.pooler(h, batch.obj_mask, union_areas=areas)

        parts: list[torch.Tensor] = []
        if self.cfg.feature_mode in {"full", "local_only"}:
            x_s = _gather_object_tensors(batch.obj_features, batch.triplet_obj_indices[..., 0])
            x_o = _gather_object_tensors(batch.obj_features, batch.triplet_obj_indices[..., 1])
            y_local = self.local_encoder(x_s, batch.rel_features, x_o)
            parts.append(y_local)

        if self.cfg.feature_mode in {"full", "global_only"}:
            if batch.global_features is None:
                raise ValueError(f"feature_mode={self.cfg.feature_mode!r} requires global_features in batch")
            y_global = self.global_proj(batch.global_features)
            parts.append(y_global)

        y_t = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        adj = build_similarity_adjacency(y_t, batch.triplet_mask, link_ratio_pct=self.cfg.link_ratio_pct)
        h = self.gat(y_t, adj, batch.triplet_mask)
        areas = (
            _triplet_union_areas(batch.obj_bboxes_norm, batch.triplet_obj_indices)
            if self.cfg.pooling_type == "bbox"
            else None
        )
        return self.pooler(h, batch.triplet_mask, union_areas=areas)
