"""GlucoFormer: compact patch transformer for CGM forecasting.

Design choices that matter for the project:
  * Glucose and covariates have SEPARATE patch embeddings that are summed. The covariate
    embedding is zero-initialized, so a glucose-only pretrained model (GlucoFM-Bench) can be
    loaded and fine-tuned with meals/wearables added without changing its starting behaviour.
  * Ablations (glucose / +meal / +wearable) are a fixed channel mask, same architecture.
  * Horizon "query" tokens sit after the past tokens; with `use_future_covariates` they also
    carry meal/activity in the horizon (scenario mode used for activity-timing simulation).
  * Two heads on the horizon tokens:
      - glucose: change from the last reading, per 5-min step
      - activity effect a(t) >= 0 per 5-min step -> handed to the ODE model (hybrid).
        Untrained in the transformer-only setting; trained through the ODE in the hybrid.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .windows import COVARIATES

MEAL_CH = {"carbs", "protein", "fat", "fiber", "meal_flag"}
WEAR_CH = {"hr", "act_kcal", "mets", "hr_obs", "act_kcal_obs", "mets_obs"}
VARIANTS = {"g": set(), "gm": MEAL_CH, "gmw": MEAL_CH | WEAR_CH, "gw": WEAR_CH}


class GlucoFormer(nn.Module):
    def __init__(self, context: int, horizon: int, patch_len: int = 6, d_model: int = 96,
                 n_heads: int = 4, n_layers: int = 3, dropout: float = 0.1,
                 variant: str = "gmw", use_future_covariates: bool = False):
        super().__init__()
        assert context % patch_len == 0 and horizon % patch_len == 0
        self.P, self.n_past, self.n_fut = patch_len, context // patch_len, horizon // patch_len
        self.variant, self.use_future = variant, use_future_covariates
        n_cov = len(COVARIATES)
        self.register_buffer("cov_mask", torch.tensor(
            [1.0 if c in VARIANTS[variant] else 0.0 for c in COVARIATES]))

        self.glu_embed = nn.Linear(patch_len, d_model)
        self.cov_embed = nn.Linear(patch_len * n_cov, d_model)
        nn.init.zeros_(self.cov_embed.weight)
        nn.init.zeros_(self.cov_embed.bias)
        self.fut_cov_embed = nn.Linear(patch_len * n_cov, d_model)
        nn.init.zeros_(self.fut_cov_embed.weight)
        nn.init.zeros_(self.fut_cov_embed.bias)

        self.fut_query = nn.Parameter(torch.randn(1, self.n_fut, d_model) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, self.n_past + self.n_fut, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.glucose_head = nn.Linear(d_model, patch_len)
        self.activity_head = nn.Linear(d_model, patch_len)

    def _patch(self, x: torch.Tensor, n: int) -> torch.Tensor:  # (B, n*P, C) -> (B, n, P*C)
        B, _, C = x.shape
        return x.reshape(B, n, self.P, C).reshape(B, n, self.P * C)

    def forward(self, x_past: torch.Tensor, x_future: torch.Tensor | None = None,
                return_hidden: bool = False) -> dict:
        B = x_past.shape[0]
        g = x_past[..., :1]                                   # (B, L, 1) scaled glucose
        cov = x_past[..., 1:] * self.cov_mask                 # (B, L, n_cov)
        tok = self.glu_embed(self._patch(g, self.n_past)) + self.cov_embed(self._patch(cov, self.n_past))

        fut = self.fut_query.expand(B, -1, -1)
        if self.use_future and x_future is not None:
            fut = fut + self.fut_cov_embed(self._patch(x_future * self.cov_mask, self.n_fut))

        h = self.encoder(torch.cat([tok, fut], dim=1) + self.pos)
        hf = self.norm(h[:, self.n_past:])                    # (B, n_fut, d)
        delta = self.glucose_head(hf).reshape(B, -1)          # (B, H) scaled change from last value
        act = F.softplus(self.activity_head(hf)).reshape(B, -1)
        out = {"delta": delta, "activity_effect": act}
        if return_hidden:
            out["hidden"] = hf                                # (B, n_fut, d) horizon-token states
        return out
