"""Extreme triplet sampling (paper Sec 4.3, Maheshwari et al. 2021)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


class ExtremeTripletSampler:
    """For each anchor: positive ~ U(top-s most similar), negative ~ U(bottom-s least similar).

    Similarity is cosine over (BLIP-2) caption embeddings. The anchor itself is never sampled.
    `s` is clamped to s_eff = max(1, min(s, (N - 1) // 2)) so tiny sets still work.
    """

    def __init__(self, caption_embeddings: torch.Tensor, s: int = 20, seed: int = 42, chunk_size: int = 1024):
        n = int(caption_embeddings.shape[0])
        if n < 2:
            raise ValueError("ExtremeTripletSampler needs at least 2 items")
        self.n = n
        self.s_eff = max(1, min(int(s), (n - 1) // 2))
        emb = F.normalize(caption_embeddings.float().cpu(), p=2, dim=-1)
        top_idx = torch.empty((n, self.s_eff), dtype=torch.long)
        bottom_idx = torch.empty((n, self.s_eff), dtype=torch.long)
        step = max(1, int(chunk_size))
        for start in range(0, n, step):
            end = min(n, start + step)
            chunk_sim = emb[start:end] @ emb.T  # [chunk, N]
            rows = torch.arange(end - start)
            cols = torch.arange(start, end)
            chunk_sim[rows, cols] = float("-inf")
            top_idx[start:end] = chunk_sim.topk(self.s_eff, dim=-1, largest=True).indices
            chunk_sim[rows, cols] = float("inf")
            bottom_idx[start:end] = chunk_sim.topk(self.s_eff, dim=-1, largest=False).indices
        self.top_idx = top_idx          # [N, s_eff]
        self.bottom_idx = bottom_idx    # [N, s_eff]
        self.generator = torch.Generator().manual_seed(int(seed))

    def reseed(self, seed: int) -> None:
        self.generator.manual_seed(int(seed))

    def sample_pos_neg_indices(self, anchor_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a = anchor_indices.long().cpu()
        pick_p = torch.randint(0, self.s_eff, (a.numel(),), generator=self.generator)
        pick_n = torch.randint(0, self.s_eff, (a.numel(),), generator=self.generator)
        pos = self.top_idx[a, pick_p]
        neg = self.bottom_idx[a, pick_n]
        return pos, neg
