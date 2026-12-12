"""Visual triplet local feature encoders (paper Eq. 1 & Table 4 ablations: gru | avg | mlp)."""
from __future__ import annotations

import torch
import torch.nn as nn


class TripletLocalEncoder(nn.Module):
    """Encodes (x_s, x_r, x_o) into a single local triplet vector y_local [B, T, d_local]."""

    def __init__(self, d_img: int, d_txt: int, d_local: int = 128, encoder_type: str = "gru"):
        super().__init__()
        if encoder_type not in {"gru", "avg", "mlp"}:
            raise ValueError(f"Unsupported encoder_type={encoder_type!r}")
        self.encoder_type = encoder_type
        self.d_local = d_local
        self.proj_vis = nn.Linear(d_img, d_local)
        self.proj_txt = nn.Linear(d_txt, d_local)

        if encoder_type == "gru":
            self.gru = nn.GRU(input_size=d_local, hidden_size=d_local, batch_first=True)
        elif encoder_type == "mlp":
            self.mlp = nn.Sequential(
                nn.Linear(3 * d_local, d_local),
                nn.ELU(),
                nn.Linear(d_local, d_local),
            )

    def forward(self, x_s: torch.Tensor, x_r: torch.Tensor, x_o: torch.Tensor) -> torch.Tensor:
        # x_s, x_o: [B, T, d_img]; x_r: [B, T, d_txt]
        bsz, t_len, _ = x_s.shape
        s_p = self.proj_vis(x_s)
        r_p = self.proj_txt(x_r)
        o_p = self.proj_vis(x_o)

        if self.encoder_type == "gru":
            seq = torch.stack([s_p, r_p, o_p], dim=2).reshape(bsz * t_len, 3, self.d_local)
            _, h_n = self.gru(seq)
            return h_n[-1].reshape(bsz, t_len, self.d_local)
        if self.encoder_type == "avg":
            return (s_p + r_p + o_p) / 3.0
        cat = torch.cat([s_p, r_p, o_p], dim=-1)
        return self.mlp(cat)
