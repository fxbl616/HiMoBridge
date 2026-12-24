"""HiMoBridge for multimodal trajectory forecasting.

Use HiMoBridge().eval() for pedestrians or HiMoBridge(nba=True).eval() for
basketball. Forward takes observed tracks only. Run this file for a CPU example.
"""

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def local_frame(obs_world: torch.Tensor, pred_len: int, d_min: float = 0.15):
    """Return the last observed position, rotation onto +y, and horizon displacement."""
    bsz, t_obs, _ = obs_world.shape
    device, dtype = obs_world.device, obs_world.dtype
    p0 = obs_world[:, -1, :]

    if t_obs < 2:
        rot = torch.eye(2, device=device, dtype=dtype).unsqueeze(0).expand(bsz, 2, 2).clone()
        v0_local = torch.zeros(bsz, 2, device=device, dtype=dtype)
        return p0, rot, v0_local

    diffs = obs_world[:, 1:, :] - obs_world[:, :-1, :]  # [B, T_obs-1, 2]
    n_steps = diffs.shape[1]
    idx = torch.arange(n_steps, device=device, dtype=dtype)
    weights = torch.exp(0.4 * idx)
    weights_sum_n = weights * (n_steps / weights.sum())  # sums to (T_obs - 1)
    d_bar = (diffs * weights_sum_n.view(1, -1, 1)).sum(dim=1)  # [B, 2]

    norms = torch.linalg.norm(d_bar, dim=-1, keepdim=True)  # [B, 1]
    moving = (norms.squeeze(-1) >= d_min)

    # Fallback: use the most recent reliable step or default to +y.
    default_h = torch.tensor([0.0, 1.0], device=device, dtype=dtype).unsqueeze(0).expand(bsz, 2).clone()
    step_norms = torch.linalg.norm(diffs, dim=-1)  # [B, n_steps]
    for s in range(n_steps - 1, -1, -1):
        valid_s = (~moving) & (step_norms[:, s] >= d_min / max(2.0, n_steps / 2.0))
        if valid_s.any():
            default_h[valid_s] = diffs[valid_s, s] / step_norms[valid_s, s].unsqueeze(-1).clamp_min(1e-6)
            # Only use the latest valid one per batch item by guarding with a mask
            moving = moving | valid_s

    # Recompute exact heading for originally moving trajectories vs stationary fallback
    norms_orig = torch.linalg.norm(d_bar, dim=-1, keepdim=True)
    is_moving_orig = norms_orig.squeeze(-1) >= d_min
    h = default_h
    h[is_moving_orig] = d_bar[is_moving_orig] / norms_orig[is_moving_orig].clamp_min(1e-6)

    hx, hy = h[:, 0], h[:, 1]
    # R = [[hy, -hx], [hx, hy]] -> R @ h = [0, 1]^T, det(R) = hx^2 + hy^2 = 1
    rot = torch.stack(
        [
            torch.stack([hy, -hx], dim=-1),
            torch.stack([hx, hy], dim=-1),
        ],
        dim=1,
    )

    # Smoothed displacement per observed frame.
    weights_unit = weights / weights.sum()
    vel_per_frame_world = (diffs * weights_unit.view(1, -1, 1)).sum(dim=1)
    vel_per_frame_local = torch.bmm(vel_per_frame_world.unsqueeze(1), rot.transpose(-1, -2)).squeeze(1)
    # Zero out tiny jitter for genuinely stationary pedestrians
    is_stationary = norms_orig.squeeze(-1) < (d_min * 0.5)
    vel_per_frame_local = torch.where(
        is_stationary.unsqueeze(-1),
        torch.zeros_like(vel_per_frame_local),
        vel_per_frame_local,
    )
    # Keep the reference 12-frame scaling order for checkpoint compatibility.
    return p0, rot, (vel_per_frame_local * 12.0) * (pred_len / 12.0)


def world_to_local(
    pts_world: torch.Tensor,
    p0: torch.Tensor,
    rot: torch.Tensor,
) -> torch.Tensor:
    """Transform [B, ..., 2] world coordinates into ego-centric local coordinates."""
    # Expand p0 and rot to match arbitrary leading dimensions after B
    bsz = p0.shape[0]
    extra_dims = pts_world.ndim - 2
    p0_view = p0.view(bsz, *([1] * extra_dims), 2)
    centered = pts_world - p0_view
    flat = centered.reshape(bsz, -1, 2)
    local_flat = torch.bmm(flat, rot.transpose(-1, -2))
    return local_flat.reshape_as(pts_world)


def local_to_world(
    pts_local: torch.Tensor,
    p0: torch.Tensor,
    rot: torch.Tensor,
) -> torch.Tensor:
    """Inverse transform from ego-centric local coordinates [B, ..., 2] to world."""
    bsz = p0.shape[0]
    extra_dims = pts_local.ndim - 2
    p0_view = p0.view(bsz, *([1] * extra_dims), 2)
    flat = pts_local.reshape(bsz, -1, 2)
    world_flat = torch.bmm(flat, rot)
    return world_flat.reshape_as(pts_local) + p0_view


def edge_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Distance from local origin (0, 0) to line segment [a, b] where a, b are [..., 2]."""
    ab = b - a
    denom = (ab * ab).sum(dim=-1).clamp_min(1e-6)
    t = (-(a * ab).sum(dim=-1) / denom).clamp(0.0, 1.0)
    closest = a + t.unsqueeze(-1) * ab
    return torch.linalg.norm(closest, dim=-1)


def compute_social_potential_and_grad(
    x: torch.Tensor,
    nei_pos_t: torch.Tensor,
    nei_vel_t: torch.Tensor,
    ego_vel: torch.Tensor,
    nei_mask: torch.Tensor,
    sigma_parallel_approaching: float = 0.85,
    sigma_parallel_calm: float = 0.55,
    sigma_perp: float = 0.45,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute anisotropic social repulsion potential V_soc and analytic spatial gradient.

    Args:
        x: [B, P, 2] query coordinates in ego local frame.
        nei_pos_t: [B, J, 2] neighbor positions at normalized time t.
        nei_vel_t: [B, J, 2] neighbor velocities (normalized time) at time t.
        ego_vel: [B, 2] ego reference velocity (normalized time), e.g. v0.
        nei_mask: [B, J] boolean/float mask (1.0 for valid neighbor, 0.0 for padding).
    Returns:
        v_soc: [B, P]
        grad_v_soc: [B, P, 2]
    """
    bsz, n_pts, _ = x.shape
    n_nei = nei_pos_t.shape[1]
    if n_nei == 0:
        return (
            torch.zeros(bsz, n_pts, device=x.device, dtype=x.dtype),
            torch.zeros(bsz, n_pts, 2, device=x.device, dtype=x.dtype),
        )

    # r: [B, P, J, 2]
    r = x.unsqueeze(2) - nei_pos_t.unsqueeze(1)
    rel_vel = nei_vel_t - ego_vel.unsqueeze(1)  # [B, J, 2]
    rel_speed = torch.linalg.norm(rel_vel, dim=-1, keepdim=True)  # [B, J, 1]

    # Unit parallel axis e_par [B, J, 2]; fallback to (0, 1) when relative speed negligible
    fallback_dir = torch.tensor([0.0, 1.0], device=x.device, dtype=x.dtype).view(1, 1, 2)
    e_par = torch.where(
        rel_speed > 0.05,
        rel_vel / rel_speed.clamp_min(1e-6),
        fallback_dir,
    )
    # Orthogonal unit vector (-ey, ex)
    e_perp = torch.stack([-e_par[..., 1], e_par[..., 0]], dim=-1)  # [B, J, 2]

    # Approaching / head-on check: neighbor moving against ego or towards query point
    heading_dot = (nei_vel_t * ego_vel.unsqueeze(1)).sum(dim=-1).unsqueeze(1)  # [B, 1, J]
    is_approaching = (heading_dot < -0.05) | ((rel_vel.unsqueeze(1) * (-r)).sum(dim=-1) > 0.05)
    sig_par = torch.where(
        is_approaching,
        torch.full_like(is_approaching, sigma_parallel_approaching, dtype=x.dtype),
        torch.full_like(is_approaching, sigma_parallel_calm, dtype=x.dtype),
    )  # [B, P, J]
    inv_var_par = 1.0 / (sig_par * sig_par)
    inv_var_perp = 1.0 / (sigma_perp * sigma_perp)

    r_par = (r * e_par.unsqueeze(1)).sum(dim=-1)  # [B, P, J]
    r_perp = (r * e_perp.unsqueeze(1)).sum(dim=-1)  # [B, P, J]

    quad = 0.5 * (r_par * r_par * inv_var_par + r_perp * r_perp * inv_var_perp)
    w_ij = nei_mask.unsqueeze(1).to(x.dtype) * torch.exp(-quad.clamp_max(40.0))  # [B, P, J]

    v_soc = w_ij.sum(dim=-1)  # [B, P]
    coeff_par = -w_ij * r_par * inv_var_par
    coeff_perp = -w_ij * r_perp * inv_var_perp
    grad_v_soc = (
        coeff_par.unsqueeze(-1) * e_par.unsqueeze(1)
        + coeff_perp.unsqueeze(-1) * e_perp.unsqueeze(1)
    ).sum(dim=2)  # [B, P, 2]
    return v_soc, grad_v_soc


class SocialField:
    """Interpolate predicted neighbors on the same time grid as each path."""

    def __init__(self, last, prediction, mask, velocity, strength):
        positions = torch.cat([last.unsqueeze(2), prediction], dim=2).transpose(1, 2)
        diffs = (positions[:, 1:] - positions[:, :-1]) * prediction.size(2)
        self.positions = positions
        self.velocities = torch.cat([diffs[:, :1], diffs], dim=1)
        self.mask = mask
        self.velocity = velocity
        self.strength = strength

    @torch.no_grad()
    def gradient(self, x, t):
        if not self.positions.size(2):
            return torch.zeros_like(x)
        steps = self.positions.size(1) - 1
        index = t.clamp(0.0, 1.0 - 1e-6) * float(steps)
        i = index.long().clamp(0, steps - 1)
        w = (index - i.to(self.positions.dtype)).view(-1, 1, 1)
        b = torch.arange(len(x), device=x.device)

        def at(values):
            return (1.0 - w) * values[b, i] + w * values[b, i + 1]

        _, grad = compute_social_potential_and_grad(
            x, at(self.positions), at(self.velocities), self.velocity, self.mask
        )
        return self.strength * grad


def _sinusoidal_1d_pos_enc(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pe = torch.zeros(length, dim, device=device, dtype=dtype)
    pos = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=dtype) * (-math.log(10000.0) / dim))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class MotionEncoder(nn.Module):
    """Encodes ego trajectory + neighbors in ego-centric SO(2) local frame."""

    def __init__(
        self,
        hidden_dim: int = 128,
        enc_layers: int = 4,
        enc_heads: int = 4,
        obs_len: int = 8,
        pred_len: int = 12,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.obs_len = obs_len
        self.pred_len = pred_len

        # Ego per-step features: pos(2), vel(2), acc(2), speed(1) -> 7
        self.ego_in_proj = nn.Sequential(
            nn.Linear(7, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        ego_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=enc_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.ego_transformer = nn.TransformerEncoder(
            ego_layer, num_layers=enc_layers, enable_nested_tensor=False
        )

        # Role embeddings: 0=generic/ped, 1=team_a, 2=team_b, 3=ball
        self.role_emb = nn.Embedding(4, hidden_dim)
        self.nei_role_emb = nn.Embedding(4, hidden_dim)
        nn.init.normal_(self.role_emb.weight, std=0.02)
        nn.init.normal_(self.nei_role_emb.weight, std=0.02)

        # Pairwise neighbor per-step features:
        # nei_pos(2), rel_pos(2), nei_vel(2), rel_vel(2), dist(1), closing_speed(1) -> 10
        self.nei_in_proj = nn.Sequential(
            nn.Linear(10, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.nei_temporal_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        rel_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=enc_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.rel_transformer = nn.TransformerEncoder(
            rel_layer, num_layers=2, enable_nested_tensor=False
        )
        self.social_cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=enc_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.social_norm = nn.LayerNorm(hidden_dim)
        self.group_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        # Auxiliary head predicting future displacements [J, pred_len, 2]
        self.nei_fut_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, pred_len * 2),
        )

    @staticmethod
    def _kinematic_features(pos_seq: torch.Tensor) -> torch.Tensor:
        """Compute [..., T, 7] kinematic features from [..., T, 2] local positions."""
        vel = torch.zeros_like(pos_seq)
        vel[..., 1:, :] = pos_seq[..., 1:, :] - pos_seq[..., :-1, :]
        vel[..., 0, :] = vel[..., 1, :] if pos_seq.shape[-2] > 1 else 0.0
        acc = torch.zeros_like(pos_seq)
        acc[..., 1:, :] = vel[..., 1:, :] - vel[..., :-1, :]
        speed = torch.linalg.norm(vel, dim=-1, keepdim=True)
        return torch.cat([pos_seq, vel, acc, speed], dim=-1)

    def forward(
        self,
        ego_obs: torch.Tensor,
        nei_obs: torch.Tensor,
        nei_mask: torch.Tensor,
        ego_role: Optional[torch.Tensor] = None,
        nei_role: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode ego and neighbors.

        Args:
            ego_obs: [B, T_obs, 2] local coordinates.
            nei_obs: [B, J, T_obs, 2] local coordinates.
            nei_mask: [B, J] float/bool mask (1 valid, 0 padding).
            ego_role: optional [B] long tensor in {0, 1, 2, 3}.
            nei_role: optional [B, J] long tensor in {0, 1, 2, 3}.
        Returns:
            c_ego: [B, D]
            c_social: [B, D]
            c_group: [B, D]
            nei_rel: [B, J, D]
            nei_pred_fut: [B, J, pred_len, 2] predicted future local positions.
        """
        bsz, t_obs, _ = ego_obs.shape
        device, dtype = ego_obs.device, ego_obs.dtype
        pe = _sinusoidal_1d_pos_enc(t_obs, self.hidden_dim, device, dtype)

        ego_kin = self._kinematic_features(ego_obs)
        ego_tok = self.ego_in_proj(ego_kin) + pe
        if ego_role is not None:
            ego_tok = ego_tok + self.role_emb(ego_role.clamp(0, 3).long()).unsqueeze(1)
        ego_tok = self.ego_transformer(ego_tok)
        c_ego = 0.5 * ego_tok[:, -1, :] + 0.5 * ego_tok.mean(dim=1)

        n_nei = nei_obs.shape[1]
        if n_nei == 0:
            c_social = torch.zeros_like(c_ego)
            c_group = torch.zeros_like(c_ego)
            nei_rel = torch.zeros(bsz, 0, self.hidden_dim, device=device, dtype=dtype)
            nei_pred_fut = torch.zeros(bsz, 0, self.pred_len, 2, device=device, dtype=dtype)
            return c_ego, c_social, c_group, nei_rel, nei_pred_fut

        # Pairwise kinematics in ego local frame
        ego_vel = ego_kin[:, :, 2:4]  # [B, T_obs, 2]
        nei_vel = torch.zeros_like(nei_obs)
        nei_vel[:, :, 1:, :] = nei_obs[:, :, 1:, :] - nei_obs[:, :, :-1, :]
        if t_obs > 1:
            nei_vel[:, :, 0, :] = nei_vel[:, :, 1, :]
        rel_pos = nei_obs - ego_obs.unsqueeze(1)  # [B, J, T_obs, 2]
        rel_vel = nei_vel - ego_vel.unsqueeze(1)  # [B, J, T_obs, 2]
        dist = torch.linalg.norm(rel_pos, dim=-1, keepdim=True)  # [B, J, T_obs, 1]
        closing_speed = -(rel_pos * rel_vel).sum(dim=-1, keepdim=True) / dist.clamp_min(1e-3)
        nei_kin = torch.cat([nei_obs, rel_pos, nei_vel, rel_vel, dist, closing_speed], dim=-1)  # [B, J, T_obs, 10]

        nei_tok = self.nei_in_proj(nei_kin.reshape(bsz * n_nei, t_obs, 10)) + pe
        _, h_last = self.nei_temporal_gru(nei_tok)
        nei_feat = h_last.squeeze(0).reshape(bsz, n_nei, self.hidden_dim)  # [B, J, D]
        if nei_role is not None:
            nei_feat = nei_feat + self.nei_role_emb(nei_role.clamp(0, 3).long())

        # Joint relational attention over [ego, neighbors]
        agent_tokens = torch.cat([c_ego.unsqueeze(1), nei_feat], dim=1)  # [B, 1+J, D]
        ego_unmasked = torch.zeros(bsz, 1, dtype=torch.bool, device=device)
        nei_pad = ~(nei_mask > 0.5)
        agent_pad = torch.cat([ego_unmasked, nei_pad], dim=1)  # [B, 1+J]
        rel_out = self.rel_transformer(agent_tokens, src_key_padding_mask=agent_pad)
        c_ego_rel = rel_out[:, 0, :]
        nei_rel = rel_out[:, 1:, :] * nei_mask.view(bsz, n_nei, 1).to(dtype)

        # Cross-attention safely handling rows where all neighbors are masked out
        valid_any = nei_mask.sum(dim=-1) > 0.5  # [B]
        c_social = torch.zeros_like(c_ego)
        c_group = torch.zeros_like(c_ego)
        if valid_any.any():
            q = c_ego_rel[valid_any].unsqueeze(1)  # [B_v, 1, D]
            kv = nei_rel[valid_any]  # [B_v, J, D]
            key_padding_mask = nei_pad[valid_any]
            attn_out, _ = self.social_cross_attn(q, kv, kv, key_padding_mask=key_padding_mask)
            c_social[valid_any] = self.social_norm(attn_out.squeeze(1))

            w = nei_mask[valid_any].to(dtype)
            w_sum = w.sum(dim=-1, keepdim=True).clamp_min(1.0)
            grp_mean = (kv * w.unsqueeze(-1)).sum(dim=1) / w_sum
            c_group[valid_any] = self.group_proj(grp_mean)

        # Auxiliary future neighbor positions [B, J, pred_len, 2]
        ego_expand = c_ego_rel.unsqueeze(1).expand(-1, n_nei, -1)
        deltas = self.nei_fut_head(torch.cat([nei_rel, ego_expand], dim=-1))
        deltas = deltas.reshape(bsz, n_nei, self.pred_len, 2)
        nei_last = nei_obs[:, :, -1:, :]  # [B, J, 1, 2]
        nei_pred_fut = nei_last + torch.cumsum(deltas, dim=2)
        nei_pred_fut = nei_pred_fut * nei_mask.view(bsz, n_nei, 1, 1).to(dtype)
        return c_ego_rel, c_social, c_group, nei_rel, nei_pred_fut


class ManifoldConstrainedHyperConnection(nn.Module):
    """Fuse streams with two layers of Sinkhorn-normalized mixing."""

    def __init__(self, hidden_dim: int = 128, num_streams: int = 3, num_layers: int = 2) -> None:
        super().__init__()
        self.num_streams = num_streams
        self.num_layers = num_layers
        self.mix_logits = nn.ParameterList(
            [nn.Parameter(torch.eye(num_streams) * 2.0) for _ in range(num_layers)]
        )
        self.stream_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim * 2),
                    nn.GELU(),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                )
                for _ in range(num_layers)
            ]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * num_streams),
            nn.Linear(hidden_dim * num_streams, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    @staticmethod
    def _sinkhorn(logits: torch.Tensor, n_iters: int = 5) -> torch.Tensor:
        mat = torch.exp(logits - logits.max())
        for _ in range(n_iters):
            mat = mat / mat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            mat = mat / mat.sum(dim=-2, keepdim=True).clamp_min(1e-6)
        return mat

    def forward(self, streams: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Fuse [B, S, D] heterogeneous streams into c_i [B, D] and tokens [B, S, D]."""
        h = streams
        for logits, mlp in zip(self.mix_logits, self.stream_mlps):
            m = self._sinkhorn(logits)  # [S, S] doubly stochastic
            mixed = torch.einsum("ij,bjd->bid", m, h)
            h = mixed + mlp(mixed)
        c_i = self.out_proj(h.reshape(h.shape[0], -1))
        return c_i, h


class ContextEncoder(nn.Module):
    """Fuse ego, social, group and optional court features."""

    def __init__(
        self,
        hidden_dim: int = 128,
        enc_layers: int = 4,
        enc_heads: int = 4,
        mhc_layers: int = 2,
        obs_len: int = 8,
        pred_len: int = 12,
    ) -> None:
        super().__init__()
        self.st_encoder = MotionEncoder(
            hidden_dim=hidden_dim,
            enc_layers=enc_layers,
            enc_heads=enc_heads,
            obs_len=obs_len,
            pred_len=pred_len,
        )
        self.arena_proj = nn.Sequential(
            nn.Linear(16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mhc = ManifoldConstrainedHyperConnection(
            hidden_dim=hidden_dim,
            num_streams=4,
            num_layers=mhc_layers,
        )

    def forward(
        self,
        ego_obs: torch.Tensor,
        nei_obs: torch.Tensor,
        nei_mask: torch.Tensor,
        ego_role: Optional[torch.Tensor] = None,
        nei_role: Optional[torch.Tensor] = None,
        arena_feat: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_ego, c_social, c_group, nei_rel, nei_pred_fut = self.st_encoder(
            ego_obs, nei_obs, nei_mask, ego_role=ego_role, nei_role=nei_role
        )
        if arena_feat is not None:
            c_scene = self.arena_proj(arena_feat)
        else:
            c_scene = torch.zeros_like(c_ego)
        streams = torch.stack([c_ego, c_social, c_group, c_scene], dim=1)  # [B, 4, D]
        c_i, mhc_tokens = self.mhc(streams)

        bsz = ego_obs.shape[0]
        device = ego_obs.device
        stream_unmasked = torch.zeros(bsz, mhc_tokens.shape[1], dtype=torch.bool, device=device)
        if nei_rel.shape[1] > 0:
            ctx_tokens = torch.cat([mhc_tokens, nei_rel], dim=1)
            ctx_pad_mask = torch.cat([stream_unmasked, ~(nei_mask > 0.5)], dim=1)
        else:
            ctx_tokens = mhc_tokens
            ctx_pad_mask = stream_unmasked
        return c_i, ctx_tokens, nei_pred_fut, ctx_pad_mask


class BranchAnchorProposalHead(nn.Module):
    """Generates branch embeddings {e_k}, terminal anchors {mu_{1,k}}, log_std, and prior q."""

    def __init__(
        self,
        hidden_dim: int = 128,
        r_max_base: float = 3.0,
        r_max_speed_scale: float = 0.85,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_secondary, self.num_branches, self.num_sub_modes = 6, 7, 3
        self.r_max_base = r_max_base
        self.r_max_speed_scale = r_max_speed_scale

        self.queries = nn.Parameter(torch.randn(1, self.num_branches, hidden_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.branch_self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True,
        )
        self.norm_sa = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.embed_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.trunk_offset_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        self.sec_offset_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )
        self.log_std_head = nn.Linear(hidden_dim, 2)
        self.logit_head = nn.Linear(hidden_dim, 1)
        self.sub_delta_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.num_sub_modes * 2),
        )
        self.sub_logit_head = nn.Linear(hidden_dim, self.num_sub_modes)
        self.sub_embed_head = nn.Linear(hidden_dim, self.num_sub_modes * hidden_dim)
        nn.init.normal_(self.sub_delta_head[-1].weight, std=0.02)
        nn.init.zeros_(self.sub_delta_head[-1].bias)
        nn.init.normal_(self.sub_embed_head.weight, std=0.02)
        nn.init.zeros_(self.sub_embed_head.bias)
        triangle = torch.tensor([[0.0, 0.34], [-0.28, -0.17], [0.28, -0.17]])
        self.register_buffer("sub_init_offsets", triangle)

        # Training-set estimates replace these defaults before optimization.
        angles_deg = [0.0, 0.0, -25.0, 25.0, -65.0, 65.0]
        scales = [0.45, 1.25, 0.92, 0.92, 0.72, 0.72]
        rad = torch.tensor([math.radians(a) for a in angles_deg], dtype=torch.float32)
        # Local frame: +y is forward (angle 0), -x is left (angle < 0), +x is right (angle > 0)
        unit_dirs = torch.stack([torch.sin(rad), torch.cos(rad)], dim=-1)  # [K, 2]
        self.register_buffer("sector_dirs", unit_dirs, persistent=True)
        self.register_buffer("sector_scales", torch.tensor(scales, dtype=torch.float32), persistent=True)
        self.register_buffer("priors_fitted", torch.zeros((), dtype=torch.bool), persistent=True)

        # Initialize log_std bias to sensible intra-mode spread (~0.25 m)
        nn.init.constant_(self.log_std_head.bias, math.log(0.25))
        nn.init.zeros_(self.log_std_head.weight)

    @torch.no_grad()
    def fit_from_local_endpoints(
        self,
        v0_all: torch.Tensor,
        y_end_all: torch.Tensor,
    ) -> None:
        """Estimate reference speeds and mirrored turn directions from training data."""
        k_sec = self.num_secondary
        if v0_all.shape[0] < 16:
            self.priors_fitted.fill_(True)
            return

        device = self.sector_dirs.device
        v0 = v0_all.to(device=device, dtype=torch.float32)
        y_end = y_end_all.to(device=device, dtype=torch.float32)
        v_mag = torch.linalg.norm(v0, dim=-1)

        min_req = 16
        mov_mask = v_mag >= 1.0
        if int(mov_mask.sum().item()) < min_req:
            mov_mask = v_mag >= 0.25
        if int(mov_mask.sum().item()) < min_req:
            v_sel, y_sel = v0, y_end
        else:
            v_sel, y_sel = v0[mov_mask], y_end[mov_mask]

        v_len = torch.linalg.norm(v_sel, dim=-1, keepdim=True).clamp_min(0.25)
        u = (y_sel / v_len).clamp(-2.5, 2.5)
        u_sym = torch.cat([u, torch.stack([-u[:, 0], u[:, 1]], dim=-1)], dim=0)  # [2N, 2]
        ang_deg = torch.rad2deg(torch.atan2(u_sym[:, 0], u_sym[:, 1]))
        rad_norm = torch.linalg.norm(u_sym, dim=-1)

        dirs_list = []
        scales_list = []
        long_mask = ang_deg.abs() <= 18.0
        brake_vals = u_sym[long_mask & (u_sym[:, 1] > 0.05) & (u_sym[:, 1] <= 0.75), 1]
        s_slow = float(torch.quantile(brake_vals, 0.20).item()) if brake_vals.numel() >= 8 else 0.43
        s_slow = max(0.38, min(0.48, s_slow))

        accel_vals = u_sym[long_mask & (u_sym[:, 1] >= 1.12) & (u_sym[:, 1] <= 2.20), 1]
        s_fast = float(torch.quantile(accel_vals, 0.65).item()) if accel_vals.numel() >= 8 else 1.28
        s_fast = max(1.20, min(1.38, s_fast))

        dirs_list.extend([[0.0, 1.0], [0.0, 1.0]])
        scales_list.extend([s_slow, s_fast])

        sector_specs = [
            (12.0, 40.0, 0.68, 0.50, 24.0, 0.92, 20.0, 32.0, 0.86, 0.96),
            (40.0, 88.0, 0.68, 0.30, 62.0, 0.72, 54.0, 68.0, 0.68, 0.78),
        ]

        for lo, hi, ang_q, rad_q, def_ang, def_sc, ang_min, ang_max, sc_min, sc_max in sector_specs:
            m = (ang_deg >= lo) & (ang_deg <= hi) & (rad_norm >= 0.25) & (rad_norm <= 1.85)
            if int(m.sum().item()) >= 8:
                a_val = float(torch.quantile(ang_deg[m], ang_q).item())
                s_val = float(torch.quantile(rad_norm[m], rad_q).item())
            else:
                a_val, s_val = def_ang, def_sc
            a_val = max(ang_min, min(ang_max, a_val))
            s_val = max(sc_min, min(sc_max, s_val))
            th = math.radians(a_val)
            dirs_list.extend([[-math.sin(th), math.cos(th)], [math.sin(th), math.cos(th)]])
            scales_list.extend([s_val, s_val])

        dirs = torch.tensor(dirs_list[:k_sec], device=device, dtype=self.sector_dirs.dtype)
        scales = torch.tensor(scales_list[:k_sec], device=device, dtype=self.sector_scales.dtype)
        self.sector_dirs.copy_(dirs)
        self.sector_scales.copy_(scales)
        self.priors_fitted.fill_(True)

    def forward(
        self,
        c_i: torch.Tensor,
        ctx_tokens: torch.Tensor,
        v0: torch.Tensor,
        ctx_pad_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute branch embeddings, anchors, terminal spreads, and soft prior.

        Args:
            c_i: [B, D] fused context vector.
            ctx_tokens: [B, S, D] context tokens.
            v0: [B, 2] smoothed local initial velocity (meters / unit normalized time).
            ctx_pad_mask: optional [B, S] bool mask (True = padded).
        """
        bsz = c_i.shape[0]
        q_in = self.queries.expand(bsz, -1, -1) + c_i.unsqueeze(1)
        attn_out, _ = self.cross_attn(q_in, ctx_tokens, ctx_tokens, key_padding_mask=ctx_pad_mask)
        h = self.norm1(q_in + attn_out)
        sa_out, _ = self.branch_self_attn(h, h, h)
        h = self.norm_sa(h + sa_out)
        h = self.norm2(h + self.ffn(h))

        e_k = self.embed_proj(h)  # [B, K+1, D]

        # Center k=0: anchored to CV extrapolation v0 + speed-adaptive bounded residual
        v0_norm = torch.linalg.norm(v0, dim=-1, keepdim=True)  # [B, 1]
        r_eff = self.r_max_base + self.r_max_speed_scale * v0_norm  # [B, 1]
        trunk_delta = r_eff * torch.tanh(self.trunk_offset_head(h[:, 0, :]) / r_eff.clamp_min(1e-3))  # [B, 2]
        mu_0 = v0 + trunk_delta  # p0 = 0 in local frame

        speed_scale_scalar = (0.10 + 0.30 * v0_norm).clamp(0.10, 6.0)  # [B, 1]
        # Secondary branches k=1..K: velocity-relative polar sector prior + speed-scaled residual
        ref_len = v0_norm.clamp(min=0.15, max=25.0)  # [B, 1]
        polar_prior = (
            self.sector_dirs.unsqueeze(0)
            * self.sector_scales.view(1, self.num_secondary, 1)
            * ref_len.unsqueeze(1)
        )  # [B, K, 2]
        sec_res = self.sec_offset_head(h[:, 1:, :]) * speed_scale_scalar.unsqueeze(1)  # [B, K, 2]
        mu_sec = polar_prior + sec_res
        mu_k = torch.cat([mu_0.unsqueeze(1), mu_sec], dim=1)  # [B, K+1, 2]

        log_sigma_k = self.log_std_head(h).clamp(-2.5, 0.60)  # [B, K+1, 2]
        logits = self.logit_head(h).squeeze(-1)  # [B, K+1]
        q_prior = F.softmax(logits, dim=-1)

        speed_scale = speed_scale_scalar.view(bsz, 1, 1, 1)
        raw_sub = (
            self.sub_delta_head(h).view(bsz, self.num_branches, self.num_sub_modes, 2)
            + self.sub_init_offsets.view(1, 1, self.num_sub_modes, 2)
        )
        sub_deltas = raw_sub * speed_scale
        # The unweighted centroid of each triplet stays on its anchor.
        sub_deltas = sub_deltas - sub_deltas.mean(dim=2, keepdim=True)

        mu_sub = mu_k.unsqueeze(2) + sub_deltas  # [B, K+1, R, 2]
        sub_logits = self.sub_logit_head(h)  # [B, K+1, R]
        sub_probs = F.softmax(sub_logits, dim=-1)

        sub_e_raw = self.sub_embed_head(h).view(bsz, self.num_branches, self.num_sub_modes, self.hidden_dim)
        sub_e_res = sub_e_raw - sub_e_raw.mean(dim=2, keepdim=True)
        e_sub = e_k.unsqueeze(2) + sub_e_res  # [B, K+1, R, D]

        return {
            "e_sub": e_sub,
            "mu_k": mu_k,
            "log_sigma_k": log_sigma_k,
            "q_prior": q_prior,
            "mu_sub": mu_sub,
            "sub_logits": sub_logits,
            "sub_probs": sub_probs,
        }


def sinusoidal_time_emb(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Create sinusoidal embedding for t of shape [...] -> [..., dim]."""
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device, dtype=t.dtype) * (-math.log(10000.0) / max(half, 1))
    )
    args = t.unsqueeze(-1) * freqs * 2.0 * math.pi
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class AdaLNZeroBlock(nn.Module):
    """Residual MLP block conditioned via AdaLN-Zero modulation."""

    def __init__(self, hidden_dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.ada_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, hidden_dim * 3),
        )
        # Zero-init modulation output for stable residual identity initialization
        nn.init.zeros_(self.ada_mod[-1].weight)
        nn.init.zeros_(self.ada_mod[-1].bias)

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada_mod(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)


class ContextAdapter(nn.Module):
    """Condition the decoder through a linear and a nonlinear path."""

    def __init__(self, context_dim, hidden_dim):
        super().__init__()
        residual = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        nn.init.zeros_(residual[-1].weight)
        nn.init.zeros_(residual[-1].bias)
        self.linear = nn.Linear(context_dim, hidden_dim)
        self.residual = residual

    def forward(self, x):
        return self.linear(x) + self.residual(x)


class BridgeGuidedDriftNet(nn.Module):
    """Endpoint attraction plus a learned time-dependent residual."""

    def __init__(
        self,
        context_dim: int = 128,
        drift_hidden_dim: int = 256,
        num_layers: int = 4,
        pred_len: int = 12,
    ) -> None:
        super().__init__()
        self.context_dim = context_dim
        self.drift_hidden_dim = drift_hidden_dim
        self.dt_min = 1.0 / float(pred_len)

        self.time_proj = nn.Sequential(
            nn.Linear(context_dim, drift_hidden_dim),
            nn.SiLU(),
            nn.Linear(drift_hidden_dim, drift_hidden_dim),
        )
        self.cond_proj = ContextAdapter(context_dim, drift_hidden_dim)
        # Inputs: x (2), mu_k - x (2), -grad_V (2) -> 6
        self.in_proj = nn.Linear(6, drift_hidden_dim)
        self.blocks = nn.ModuleList(
            [AdaLNZeroBlock(drift_hidden_dim, drift_hidden_dim) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(drift_hidden_dim)
        self.out_proj = nn.Linear(drift_hidden_dim, 2)

    def forward(self, x, t, c_i, e_k, mu_k, grad_v, z_target):
        t_emb = self.time_proj(sinusoidal_time_emb(t, self.context_dim))
        cond = t_emb + self.cond_proj(c_i + e_k)
        # Compress extreme gradients smoothly while preserving sign & direction
        neg_grad = -torch.tanh(grad_v / 10.0) * 10.0
        feats = torch.cat([x, mu_k - x, neg_grad], dim=-1)
        h = self.in_proj(feats)
        for blk in self.blocks:
            h = blk(h, cond)
        residual = self.out_proj(self.out_norm(h))
        remaining = (1.0 - t).unsqueeze(-1)
        return (z_target - x) / remaining.clamp_min(self.dt_min) + remaining.clamp_min(0.0) * residual


@torch.no_grad()
def select_goals(proposal):
    """Rank 21 candidates, breaking score ties by the original triplet order."""
    # Preserve the reference float32 distance and float64 ranking arithmetic.
    goals = proposal["mu_sub"].flatten(1, 2)
    q = proposal["q_prior"].float().cpu().numpy()
    pi = proposal["sub_probs"].float().cpu().numpy()
    xy = goals.float().cpu().numpy()
    q = q / q.sum(axis=1, keepdims=True)
    diff = xy[:, :, None, :] - xy[:, None, :, :]
    distances = np.sqrt((diff * diff).sum(-1) + 1e-12)
    diagonal = np.arange(21)
    distances[:, diagonal, diagonal] = 1e6
    spacing = distances.min(-1).clip(min=1e-3).astype(np.float64)
    score = np.sqrt(q.astype(np.float64).clip(min=1e-8))[:, :, None] * pi.astype(np.float64).clip(min=1e-6)
    score = score.reshape(-1, 21) * np.sqrt(spacing)
    ids = np.argsort(-score, axis=1, kind="stable")[:, :20]
    mass = (q[:, :, None] * pi).reshape(-1, 21)
    mass = np.take_along_axis(mass, ids, axis=1).astype(np.float64).clip(min=1e-6)
    weights = torch.as_tensor(mass / mass.sum(1, keepdims=True), device=goals.device, dtype=goals.dtype)
    return torch.as_tensor(ids, device=goals.device), weights


class HiMoBridge(nn.Module):
    """Seven anchors, three goals per anchor and a shared residual bridge."""

    def __init__(self, nba=False):
        super().__init__()
        self.nba = nba
        self.obs_len, self.pred_len = (10, 20) if nba else (8, 12)
        self.encoder = ContextEncoder(obs_len=self.obs_len, pred_len=self.pred_len)
        self.proposal_head = BranchAnchorProposalHead(
            r_max_base=4.0 if nba else 3.0, r_max_speed_scale=1.05 if nba else 0.85
        )
        self.drift_net = BridgeGuidedDriftNet(pred_len=self.pred_len)

    def _encode(self, history):
        obs = history["obs_traj"]
        if obs.shape[1:] != (self.obs_len, 2):
            raise ValueError(f"Expected obs_traj [B, {self.obs_len}, 2]")
        p0, rot, v = local_frame(obs, self.pred_len)
        ego = world_to_local(obs, p0, rot)
        neighbors = world_to_local(history["nei_obs"], p0, rot)
        mask = history["nei_mask"]
        arena = None
        if "arena_info" in history:
            court = world_to_local(history["arena_info"], p0, rot)
            sides = [edge_distance(court[:, j], court[:, (j + 1) % 4]) for j in range(4)]
            arena = torch.cat([torch.stack(sides, -1) / 15.0, court.flatten(1) / 28.0], -1)
        c, tokens, forecast, pad = self.encoder(
            ego, neighbors, mask, history.get("ego_role"), history.get("nei_role"), arena
        )
        proposal = self.proposal_head(c, tokens, v, ctx_pad_mask=pad)
        field = SocialField(neighbors[:, :, -1], forecast, mask, v, 0.05 if self.nba else 0.5)
        return p0, rot, c, proposal, field

    def _decode(self, context, codes, anchors, goals, field):
        """Euler integration. The attraction target moves from the anchor to the goal."""
        step = 1.0 / self.pred_len
        context = context[:, None].expand(-1, goals.size(1), -1)
        x = torch.zeros_like(goals)
        frames = []
        for n in range(self.pred_len):
            time = n * step
            t = goals.new_full((len(goals),), time)
            target = anchors + min(1.0, (time + step) / 0.20) * (goals - anchors)
            velocity = self.drift_net(
                x, t[:, None].expand_as(x[..., 0]), context, codes, anchors, field.gradient(x, t), target
            )
            x = x + velocity * step
            frames.append(x)
        return torch.stack(frames, dim=2)

    def forward(self, history):
        """Predict paths from observed trajectories.

        The input dictionary contains obs_traj [B,H,2], nei_obs [B,J,H,2]
        and nei_mask [B,J]. For basketball add ego_role [B], nei_role [B,J]
        and arena_info [B,6,2]. Each forecast is returned in input coordinates.
        Evaluation retains 20 hypotheses. Training mode exposes all 21.
        """
        allowed = {"obs_traj", "nei_obs", "nei_mask", "ego_role", "nei_role", "arena_info"}
        if set(history) - allowed:
            raise ValueError("Prediction accepts observation fields only")
        p0, rot, c, prop, field = self._encode(history)
        if self.training:
            ids = torch.arange(21, device=c.device).expand(len(c), -1)
            weights = (prop["q_prior"][:, :, None] * prop["sub_probs"]).flatten(1, 2)
        else:
            ids, weights = select_goals(prop)
        row = torch.arange(len(c), device=c.device)[:, None]
        anchors = prop["mu_k"][row, ids // 3]
        goals = prop["mu_sub"].flatten(1, 2)[row, ids]
        codes = prop["e_sub"].flatten(1, 2)[row, ids]
        paths = self._decode(c, codes, anchors, goals, field)
        return {
            "paths": local_to_world(paths, p0, rot),
            "goals": local_to_world(goals, p0, rot),
            "weights": weights,
            "ids": ids,
        }


if __name__ == "__main__":
    # Synthetic geometry and random weights demonstrate the input/output shapes.
    torch.manual_seed(42)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = HiMoBridge().eval()
    history = {
        "obs_traj": torch.randn(2, 8, 2).cumsum(dim=1),
        "nei_obs": torch.randn(2, 3, 8, 2).cumsum(dim=2),
        "nei_mask": torch.tensor([[1, 1, 0], [0, 0, 0]], dtype=torch.float32),
    }
    with torch.inference_mode():
        result = model(history)
    assert result["paths"].shape == (2, 20, 12, 2)
    assert torch.isfinite(result["paths"]).all()
    torch.testing.assert_close(result["weights"].sum(dim=1), torch.ones(2))
    print("Predicted paths:", tuple(result["paths"].shape))
