"""Unified Phase-2 Classifier: PRISM (Pre-projection Residual Incremental Subspace Modeling).

Combines:
  1. Adaptive Schur-Residual Layer-SNR Gate across multi-layer asymmetric features
     (e.g. ``[512, 512, 512, 768]``) or single-layer ``768d`` pre-projection features.
  2. Dimension-invariant regularized visual-text CCA projection (``99%`` energy).
  3. Clean rank-bounded orthogonal complement (``b_clean``, max rank ``K - 1``)
     and Spill Variance Gate.
  4. Sample-density shrunk Mahalanobis QDA (exact covariance mode for single layer;
     Chan's low-rank SVD for multi-layer).
  5. Closed-form Leave-One-Class-Out R^2 & Angular Margin text-logit gating (default ``"joint"``).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

TEXT_GATE_MODES: Tuple[str, ...] = ("joint", "margin", "loo", "gmean", "none")
CCA_EPS_MODES: Tuple[str, ...] = ("absolute", "relative")


def _unit(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _flatten_blocks(feats: torch.Tensor, layer_dims: Optional[Sequence[int]] = None) -> torch.Tensor:
    """Normalize each layer block independently and scale uniformly by ``1 / sqrt(M)``."""
    if feats.ndim == 2:
        if layer_dims is not None and len(layer_dims) > 1:
            m = len(layer_dims)
            blocks = torch.split(feats.float(), list(layer_dims), dim=1)
            return torch.cat([_unit(b) / (m ** 0.5) for b in blocks], dim=1)
        return _unit(feats.float())
    n, m, d = feats.shape
    u = _unit(feats.float()) / (m ** 0.5)
    return u.reshape(n, m * d)


def _adaptive_shrink(n_bar: float, shrink: Optional[float]) -> float:
    if shrink is not None:
        return float(shrink)
    return min(0.92, max(0.65, 1.0 - 0.4 * (n_bar / (n_bar + 100.0))))


def _quad_loglik(
    z_all: torch.Tensor,
    mus: torch.Tensor,
    invs: torch.Tensor,
    chunk: int = 1024,
) -> torch.Tensor:
    p_mu = torch.einsum("krs,ks->kr", invs, mus)
    mu_p_mu = (mus * p_mu).sum(-1)
    out = []
    for s in range(0, len(z_all), chunk):
        z = z_all[s : s + chunk]
        zpz = torch.einsum("br,krs,bs->bk", z, invs, z)
        out.append(-0.5 * (zpz - 2.0 * (z @ p_mu.T) + mu_p_mu[None, :]))
    return torch.cat(out, dim=0)


def _select_layers_snr(
    ids: List[int],
    total: int,
    n_map: Dict[int, int],
    s1_map: Dict[int, torch.Tensor],
    g_xx: torch.Tensor,
    layer_dims: Sequence[int],
    reg_eps_base: float,
    adaptive_cca_reg: bool,
    snr_thresh: float,
) -> Tuple[List[int], List[float]]:
    """Keep blocks whose sequential Schur residual passes a Hotelling-Lawley SNR gate."""
    m_total = len(layer_dims)
    if m_total <= 1 or snr_thresh <= 0.0:
        return list(range(m_total)), [1.0 for _ in range(max(m_total - 1, 0))]

    offsets = [0]
    for ld in layer_dims:
        offsets.append(offsets[-1] + int(ld))

    tot = float(total)
    k_cls = max(len(ids), 1)
    n_bar = tot / float(k_cls)
    inv_n_mean = sum(1.0 / float(max(n_map[c], 1)) for c in ids) / float(k_cls)
    mean_x = sum(s1_map[c] for c in ids) / tot
    cov_xx = (g_xx / tot) - torch.outer(mean_x, mean_x)
    sw_mat = g_xx.clone()
    for c in ids:
        s1 = s1_map[c]
        sw_mat = sw_mat - torch.outer(s1, s1) / float(max(n_map[c], 1))
    sigma_w = 0.5 * (sw_mat + sw_mat.T) / max(total - k_cls, 1)
    raw_means = torch.stack([s1_map[c] / float(max(n_map[c], 1)) for c in ids])

    eps_base = max(reg_eps_base, 1.0 / max(n_bar ** 2, 1e-12)) if adaptive_cca_reg else reg_eps_base
    cond_idx: List[int] = list(range(offsets[-2], offsets[-1]))
    kept: List[int] = [m_total - 1]
    snr_by_idx: Dict[int, float] = {}

    for li in range(m_total - 2, -1, -1):
        sl_i = slice(offsets[li], offsets[li + 1])
        d_i = int(layer_dims[li])
        idx_c = torch.tensor(cond_idx, dtype=torch.long)
        d_c = int(idx_c.numel())

        cov_cc = cov_xx.index_select(0, idx_c).index_select(1, idx_c) + (eps_base / float(m_total)) * torch.eye(d_c, dtype=torch.double)
        cov_cc = 0.5 * (cov_cc + cov_cc.T)
        w = torch.linalg.solve(cov_cc, cov_xx.index_select(0, idx_c)[:, sl_i])

        sw_cc = sigma_w.index_select(0, idx_c).index_select(1, idx_c)
        sw_ci = sigma_w.index_select(0, idx_c)[:, sl_i]
        sw_r = sigma_w[sl_i, sl_i] - w.T @ sw_ci - sw_ci.T @ w + w.T @ sw_cc @ w
        sw_r = 0.5 * (sw_r + sw_r.T)

        res_m = (raw_means[:, sl_i] - mean_x[sl_i][None, :]) - (
            raw_means.index_select(1, idx_c) - mean_x.index_select(0, idx_c)[None, :]
        ) @ w
        diff_r = res_m - res_m.mean(dim=0, keepdim=True)
        sb_r = (diff_r.T @ diff_r) / max(k_cls - 1, 1)
        sb_r = 0.5 * (sb_r + sb_r.T)

        mean_var_i = float(sw_r.trace().clamp_min(1e-12)) / float(d_i)
        eps_i = eps_base * mean_var_i * float(m_total)
        reg_sw = sw_r + eps_i * torch.eye(d_i, dtype=torch.double)

        t2_hl = float(torch.linalg.solve(reg_sw, sb_r).trace().clamp_min(0.0))
        df_eff = float(torch.linalg.solve(reg_sw, sw_r).trace().clamp_min(1e-12))
        snr = max(0.0, 1.0 - (inv_n_mean * df_eff) / max(t2_hl, 1e-12))
        snr_by_idx[li] = round(snr, 4)
        if snr >= snr_thresh:
            kept.append(li)
            cond_idx.extend(range(offsets[li], offsets[li + 1]))

    return sorted(kept), [snr_by_idx[i] for i in range(m_total - 1)]


def _solve_spill_projection(
    ids: List[int],
    total: int,
    n_map: Dict[int, int],
    s1_map: Dict[int, torch.Tensor],
    g_xx: torch.Tensor,
    g_xt: torch.Tensor,
    g_tt: torch.Tensor,
    sum_t: torch.Tensor,
    d: int,
    reg_eps_base: float,
    energy_threshold: float,
    gamma: float,
    max_r_perp: int,
    adaptive_cca_reg: bool,
    scale_eps_by_layer_dim: Optional[int] = None,
    cca_eps: str = "relative",
    cca_eps_rel: float = 0.1,
) -> Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Compute dimension-invariant CCA + clean rank-bounded ``b_clean`` Spill orthogonal basis.

    ``cca_eps="relative"`` regularizes both CCA covariances with ``cca_eps_rel * tr(Sigma_W) / d``
    instead of the absolute ``max(reg_eps, 1/n_bar^2)``; the canonical directions then equal the
    Fisher directions of ``(Sigma_B, Sigma_W + eps I)``, which stays well-posed when ``d`` is large.
    """
    tot = float(total)
    k_cls = max(len(ids), 1)
    n_bar = tot / float(k_cls)
    if cca_eps == "relative":
        tr_sw = float(g_xx.trace()) - sum(float(s1_map[c].pow(2).sum()) / float(n_map[c]) for c in ids)
        eps_base = cca_eps_rel * max(tr_sw, 1e-12) / max(total - k_cls, 1) / float(d)
    else:
        eps_base = max(reg_eps_base, 1.0 / max(n_bar ** 2, 1e-12)) if adaptive_cca_reg else reg_eps_base

    sum_x = sum(s1_map[c] for c in ids)
    mean_x = sum_x / tot
    mean_t = sum_t / tot
    cov_xx_raw = (g_xx / tot) - torch.outer(mean_x, mean_x)
    if cca_eps != "relative" and scale_eps_by_layer_dim is not None and 0 < scale_eps_by_layer_dim < d:
        tr_all_avg = float(cov_xx_raw.trace().clamp_min(1e-12)) / float(d)
        tr_last_avg = float(
            cov_xx_raw[-scale_eps_by_layer_dim:, -scale_eps_by_layer_dim:].trace().clamp_min(1e-12)
        ) / float(scale_eps_by_layer_dim)
        eps_x = eps_base * (tr_all_avg / tr_last_avg)
    else:
        eps_x = eps_base

    cov_xx = cov_xx_raw + eps_x * torch.eye(d, dtype=torch.double)
    cov_tt = (g_tt / tot) - torch.outer(mean_t, mean_t) + eps_base * torch.eye(g_tt.shape[0], dtype=torch.double)
    cov_xt = (g_xt / tot) - torch.outer(mean_x, mean_t)

    ev_x, u_x = torch.linalg.eigh(0.5 * (cov_xx + cov_xx.T))
    ev_t, u_t = torch.linalg.eigh(0.5 * (cov_tt + cov_tt.T))
    wx = (u_x * ev_x.clamp_min(1e-8).rsqrt().unsqueeze(0)) @ u_x.T
    wt = (u_t * ev_t.clamp_min(1e-8).rsqrt().unsqueeze(0)) @ u_t.T

    v_svd, s_svd, _ = torch.linalg.svd(wx @ cov_xt @ wt, full_matrices=False)
    energy = s_svd ** 2
    e_sum = float(energy.sum().item())
    if e_sum <= 1e-12:
        r_cca = 1
    else:
        cum = torch.cumsum(energy, dim=0) / e_sum
        hits = torch.where(cum >= energy_threshold)[0]
        r_cca = max(1, min(int(hits[0].item() + 1) if hits.numel() > 0 else len(s_svd), len(s_svd)))
    rho_r = s_svd[:r_cca].clamp_min(1e-6)
    g_cca = (wx @ v_svd[:, :r_cca]) * rho_r[None, :]

    sw_mat = g_xx.clone()
    for c in ids:
        s1 = s1_map[c]
        sw_mat = sw_mat - torch.outer(s1, s1) / float(n_map[c])
    sigma_w = 0.5 * (sw_mat + sw_mat.T) / max(total - k_cls, 1)

    tr_w = float(sigma_w.trace().clamp_min(1e-12))
    pr_w = float((tr_w ** 2) / sigma_w.pow(2).sum().clamp_min(1e-12))

    q_can, _ = torch.linalg.qr(g_cca, mode="reduced")
    p_perp = torch.eye(d, dtype=torch.double) - q_can @ q_can.T
    last_spill = max(0.0, float((p_perp * sigma_w).sum() / tr_w))

    room = max(0, d - r_cca)
    enabled = gamma > 0.0 and max_r_perp > 0 and room > 0
    raw_means = torch.stack([s1_map[c] / float(n_map[c]) for c in ids])

    g_full = g_cca
    if enabled:
        n_vec = torch.tensor([n_map[c] for c in ids], dtype=torch.double)
        mu_global = (n_vec[:, None] * raw_means).sum(dim=0) / max(tot, 1.0)
        diff_m = raw_means - mu_global[None, :]
        w_cls = n_vec / max(n_bar, 1.0)
        sigma_b = ((diff_m.T * w_cls[None, :]) @ diff_m) / max(k_cls - 1, 1)
        sigma_b = 0.5 * (sigma_b + sigma_b.T)

        sig_perp = p_perp @ sigma_b @ p_perp
        sig_perp = 0.5 * (sig_perp + sig_perp.T)
        ev, u_perp = torch.linalg.eigh(sig_perp)
        room_sel = min(room, max(0, k_cls - 1))
        ev, u_perp = ev.flip(0).clamp_min(0.0)[:room_sel], u_perp.flip(1)[:, :room_sel]
        pos_b = ev > 1e-10
        ev, u_perp = ev[pos_b], u_perp[:, pos_b]
        w_var = ((u_perp.T @ sigma_w) * u_perp.T).sum(dim=1).clamp_min(0.0)

        v_can = float(torch.trace(q_can.T @ sigma_w @ q_can)) / max(r_cca, 1)
        keep = (w_var >= v_can).nonzero().flatten()
        ev, u_perp, w_var = ev[keep], u_perp[:, keep], w_var[keep]
        support = max(0, total - k_cls - r_cca - 1)
        r_perp = min(int(keep.numel()), max_r_perp, support)
        if r_perp > 0:
            valid = int((w_var[:r_perp] > 1e-10).sum().item())
            r_perp = min(r_perp, valid)
        if r_perp > 0:
            ev_w_sel = w_var[:r_perp].clamp_min(1e-12)
            u_sel = u_perp[:, :r_perp]
            mean_cca_var = float((rho_r ** 2).mean().clamp_min(1e-12))
            mean_perp_var = float(ev_w_sel.mean().clamp_min(1e-12))
            c_scale = (mean_cca_var / mean_perp_var) ** 0.5
            g_perp = (gamma * c_scale) * u_sel
            g_full = torch.cat([g_cca, g_perp], dim=1)

    return n_bar, mean_x, g_full, g_cca, sigma_w, raw_means, last_spill, pr_w


def _fit_text_ridge_stats(
    ids: List[int],
    text_embeddings: torch.Tensor,
    raw_means: torch.Tensor,
    mean_x: torch.Tensor,
    g_cca: torch.Tensor,
    text_logit_weight: float,
    text_logit_gate: str,
    n_bar: float,
) -> Tuple[torch.Tensor, float, float, float]:
    """Fit Ridge text->visual map and compute LOO R^2 / canonical angular margin gates."""
    k_cls = len(ids)
    t_cls = text_embeddings[ids].double()
    t_c = t_cls - t_cls.mean(dim=0, keepdim=True)
    m_mean = raw_means.mean(dim=0, keepdim=True)
    m_c = raw_means - m_mean
    gram_t = t_c @ t_c.T
    lam = 0.1 * float(gram_t.trace().clamp_min(1e-12)) / max(k_cls, 1)
    eye_k = torch.eye(k_cls, dtype=torch.double)
    h_mat = gram_t @ torch.linalg.solve(gram_t + lam * eye_k, eye_k)
    m_hat_c = h_mat @ m_c
    m_hat = m_mean + m_hat_c
    txt_proto_cca = F.normalize((m_hat - mean_x[None, :]) @ g_cca, dim=-1)

    if k_cls < 2:
        r2_loo = 0.0
        ang_margin = 0.0
    else:
        h_diag = h_mat.diagonal().clamp(max=1.0 - 1e-6)
        e_loo = (m_c - m_hat_c) / (1.0 - h_diag)[:, None]
        denom = float(m_c.pow(2).sum().clamp_min(1e-12))
        r2_loo = max(0.0, 1.0 - float(e_loo.pow(2).sum()) / denom)

        sim = txt_proto_cca @ txt_proto_cca.T
        off_mask = ~torch.eye(k_cls, dtype=torch.bool)
        all_cos = float(sim[off_mask].mean())
        nn_cos = float(sim.masked_fill(~off_mask, -2.0).max(dim=1).values.mean())
        ang_margin = max(0.0, min(1.0, (1.0 - nn_cos) / max(1.0 - all_cos, 1e-6)))

    if text_logit_gate == "none":
        gate_mult = 1.0
    elif text_logit_gate == "loo":
        gate_mult = r2_loo
    elif text_logit_gate == "margin":
        gate_mult = ang_margin if r2_loo > 0.0 else 0.0
    elif text_logit_gate == "joint":
        gate_mult = r2_loo * ang_margin
    elif text_logit_gate == "gmean":
        gate_mult = (r2_loo * ang_margin) ** 0.5
    else:
        raise ValueError(f"Unknown text_logit_gate {text_logit_gate!r}; expected one of {TEXT_GATE_MODES}")

    eff_w = float(text_logit_weight) * gate_mult * (100.0 / (100.0 + n_bar))
    return txt_proto_cca, eff_w, r2_loo, ang_margin


def _fuse_text_logits(
    vis_logits: torch.Tensor,
    z_centered: torch.Tensor,
    g_cca: torch.Tensor,
    txt_proto_cca: torch.Tensor,
    eff_w: float,
) -> torch.Tensor:
    if vis_logits.shape[1] < 2 or eff_w <= 0.0:
        return vis_logits
    txt_cos = F.normalize(z_centered @ g_cca, dim=-1) @ txt_proto_cca.T
    vis_z = (vis_logits - vis_logits.mean(dim=-1, keepdim=True)) / vis_logits.std(dim=-1, keepdim=True).clamp_min(1e-6)
    txt_z = (txt_cos - txt_cos.mean(dim=-1, keepdim=True)) / txt_cos.std(dim=-1, keepdim=True).clamp_min(1e-6)
    return vis_z + eff_w * txt_z


class PRISM(nn.Module):
    """Unified PRISM Classifier (Hybrid Multi-Layer & Pre-Projection Residual Subspace Modeling).

    When ``len(layer_dims) == 1`` and ``cov_mode="auto"`` (or ``"exact"``), uses exact
    full-rank per-class scatter matrices (``~2 MB`` for 768d); when ``len(layer_dims) > 1``,
    automatically uses Schur Layer-SNR gating, dimension-invariant CCA regularization, and
    Chan's low-rank SVD per-class covariance transport (``rank_k=16``).
    """

    def __init__(
        self,
        feat_dim: int = 2304,
        layer_dims: Optional[Sequence[int]] = (512, 512, 512, 768),
        cov_mode: str = "auto",
        rank_k: int = 16,
        shrink: Optional[float] = None,
        ridge: float = 0.08,
        energy_threshold: float = 0.99,
        gamma: float = 0.35,
        max_r_perp: int = 300,
        reg_eps: float = 1e-4,
        adaptive_cca_reg: bool = True,
        scale_cca_reg_by_dim: bool = True,
        layer_snr_thresh: float = 0.25,
        text_logit_weight: float = 0.20,
        text_logit_gate: str = "joint",
        text_embeddings: Optional[torch.Tensor] = None,
        cca_eps: str = "relative",
        cca_eps_rel: float = 0.1,
    ) -> None:
        if cov_mode not in ("auto", "exact", "lowrank"):
            raise ValueError(f"Unknown cov_mode {cov_mode!r}; expected 'auto', 'exact', or 'lowrank'")
        if text_logit_gate not in TEXT_GATE_MODES:
            raise ValueError(f"Unknown text_logit_gate {text_logit_gate!r}; expected one of {TEXT_GATE_MODES}")
        if cca_eps not in CCA_EPS_MODES:
            raise ValueError(f"Unknown cca_eps {cca_eps!r}; expected one of {CCA_EPS_MODES}")
        super().__init__()
        self.feat_dim = int(feat_dim)
        if layer_dims is not None:
            dims_t = tuple(int(v) for v in layer_dims)
            if not dims_t or any(v <= 0 for v in dims_t) or sum(dims_t) != self.feat_dim:
                raise ValueError(f"Invalid layer_dims {dims_t} for feat_dim={self.feat_dim}")
            self.layer_dims_cfg: Optional[Tuple[int, ...]] = dims_t
        else:
            self.layer_dims_cfg = (self.feat_dim,)

        if cov_mode == "auto":
            self.cov_mode = "exact" if len(self.layer_dims_cfg) == 1 else "lowrank"
        else:
            self.cov_mode = cov_mode

        self.rank_k = int(rank_k)
        self.shrink: Optional[float] = None if shrink is None else float(shrink)
        self.ridge = float(ridge)
        self.energy_threshold = float(energy_threshold)
        self.gamma = float(gamma)
        self.max_r_perp = int(max_r_perp)
        self.reg_eps = float(reg_eps)
        self.adaptive_cca_reg = bool(adaptive_cca_reg)
        self.scale_cca_reg_by_dim = bool(scale_cca_reg_by_dim)
        self.layer_snr_thresh = float(layer_snr_thresh)
        self.text_logit_weight = float(text_logit_weight)
        self.text_logit_gate = str(text_logit_gate)
        self.cca_eps = str(cca_eps)
        self.cca_eps_rel = float(cca_eps_rel)
        self.text_embeddings: Optional[torch.Tensor] = None
        if text_embeddings is not None:
            self.set_text_embeddings(text_embeddings)
        self.reset()

    def set_text_embeddings(self, t: torch.Tensor) -> None:
        self.text_embeddings = _unit(t.detach().float()).cpu()

    def reset(self) -> None:
        d = self.feat_dim
        self._total = 0
        self._g_xx = torch.zeros(d, d, dtype=torch.double)
        self._g_xt: Optional[torch.Tensor] = None
        self._g_tt: Optional[torch.Tensor] = None
        self._sum_t: Optional[torch.Tensor] = None
        self._n: Dict[int, int] = {}
        self._s1: Dict[int, torch.Tensor] = {}
        self._s2: Dict[int, torch.Tensor] = {}
        self._factors: Dict[int, torch.Tensor] = {}
        self._dirty = True
        self._cache = None
        self._txt_cache: Optional[Tuple[torch.Tensor, float]] = None
        self.last_r = 0
        self.last_r_perp = 0
        self.last_pr_w = 0.0
        self.last_spill = 0.0
        self.last_shrink = 0.88 if self.shrink is None else self.shrink
        self.last_kept_layers: List[int] = []
        self.last_layer_snrs: List[float] = []
        self.last_text_r2_loo = 0.0
        self.last_text_margin = 0.0
        self.last_text_w = 0.0

    def class_ids(self) -> List[int]:
        return sorted(self._n)

    def memory_mb(self, dtype_bytes: int = 2) -> float:
        """Approximate stored classifier state in MB (default ``fp16``)."""
        d = self.feat_dim
        dt = int(self.text_embeddings.shape[1]) if self.text_embeddings is not None else 512
        k_cls = len(self._n)
        if self.cov_mode == "exact":
            r_tot = max(self.last_r + self.last_r_perp, 1)
            n_elem = d * dt + dt * dt + k_cls * (r_tot * r_tot + d)
        else:
            n_elem = d * d + d * dt + dt * dt + k_cls * d
            n_elem += sum(int(b.numel()) for b in self._factors.values())
        return round(n_elem * dtype_bytes / (1024.0 * 1024.0), 2)

    @torch.no_grad()
    def add_task(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        text_features: Optional[torch.Tensor] = None,
    ) -> None:
        if features.numel() == 0:
            return
        if text_features is not None:
            self.set_text_embeddings(text_features)
        if self.text_embeddings is None:
            raise ValueError("PRISM requires text_embeddings before add_task().")

        x = _flatten_blocks(features.detach().cpu(), layer_dims=self.layer_dims_cfg).double()
        y = labels.detach().long().cpu()
        t_y = self.text_embeddings[y].double()
        dt = int(t_y.shape[1])
        if self._g_xt is None:
            self._g_xt = torch.zeros(self.feat_dim, dt, dtype=torch.double)
            self._g_tt = torch.zeros(dt, dt, dtype=torch.double)
            self._sum_t = torch.zeros(dt, dtype=torch.double)

        self._total += int(x.shape[0])
        self._g_xx = self._g_xx + x.T @ x
        self._g_xt = self._g_xt + x.T @ t_y
        self._g_tt = self._g_tt + t_y.T @ t_y
        self._sum_t = self._sum_t + t_y.sum(dim=0)

        for c in torch.unique(y).tolist():
            ci = int(c)
            xc = x[y == ci]
            n_new = int(xc.shape[0])
            s1_new = xc.sum(dim=0)

            if self.cov_mode == "exact":
                s2_new = xc.T @ xc
                if ci in self._n:
                    self._n[ci] += n_new
                    self._s1[ci] = self._s1[ci] + s1_new
                    self._s2[ci] = self._s2[ci] + s2_new
                else:
                    self._n[ci] = n_new
                    self._s1[ci] = s1_new
                    self._s2[ci] = s2_new
            else:
                mu_new = s1_new / max(n_new, 1)
                xc_cent = xc - mu_new
                if n_new > 1 and self.rank_k > 0:
                    _, s_vals, vh = torch.linalg.svd(xc_cent, full_matrices=False)
                    k_new = min(self.rank_k, len(s_vals))
                    b_new = vh[:k_new].T * s_vals[:k_new].unsqueeze(0)
                else:
                    b_new = torch.zeros(self.feat_dim, 0, dtype=torch.double)

                if ci in self._n:
                    n_old = self._n[ci]
                    mu_old = self._s1[ci] / max(n_old, 1)
                    self._n[ci] = n_old + n_new
                    self._s1[ci] = self._s1[ci] + s1_new
                    bridge_w = (float(n_old * n_new) / float(n_old + n_new)) ** 0.5
                    bridge = bridge_w * (mu_old - mu_new).unsqueeze(1)
                    merged = torch.cat([self._factors[ci].double(), b_new, bridge], dim=1)
                    _, s_m, vh_m = torch.linalg.svd(merged.T, full_matrices=False)
                    k_keep = min(self.rank_k, len(s_m))
                    self._factors[ci] = (vh_m[:k_keep].T * s_m[:k_keep].unsqueeze(0)).float().contiguous()
                else:
                    self._n[ci] = n_new
                    self._s1[ci] = s1_new
                    self._factors[ci] = b_new.float().contiguous()

        self._dirty = True

    def _exact_scatter(self, c: int, idx_t: Optional[torch.Tensor], sc: float) -> torch.Tensor:
        n_c = self._n[c]
        s1 = self._s1[c]
        s2 = self._s2[c]
        if idx_t is not None:
            s1 = s1.index_select(0, idx_t) * sc
            s2 = s2.index_select(0, idx_t).index_select(1, idx_t) * (sc * sc)
        raw = s2 - torch.outer(s1, s1) / max(n_c, 1)
        return 0.5 * (raw + raw.T)

    def _refresh(self) -> None:
        ids = self.class_ids()
        dims = self.layer_dims_cfg or (self.feat_dim,)
        m_total = len(dims)
        if m_total > 1 and self.layer_snr_thresh > 0.0:
            kept, snrs = _select_layers_snr(
                ids, self._total, self._n, self._s1, self._g_xx, dims,
                self.reg_eps, self.adaptive_cca_reg, self.layer_snr_thresh,
            )
            self.last_kept_layers = kept
            self.last_layer_snrs = snrs
        else:
            kept = list(range(m_total))
            self.last_kept_layers = kept
            self.last_layer_snrs = []

        if len(kept) < m_total:
            offsets = [0]
            for ld in dims:
                offsets.append(offsets[-1] + ld)
            idx_slices: List[int] = []
            for li in kept:
                idx_slices.extend(range(offsets[li], offsets[li + 1]))
            idx_t = torch.tensor(idx_slices, dtype=torch.long)
            sc = (float(m_total) / float(len(kept))) ** 0.5
            sc2 = float(m_total) / float(len(kept))
            s1_sub = {c: self._s1[c].index_select(0, idx_t) * sc for c in ids}
            g_xx_sub = self._g_xx.index_select(0, idx_t).index_select(1, idx_t) * sc2
            g_xt_sub = self._g_xt.index_select(0, idx_t) * sc
            factors_sub = {c: self._factors[c].index_select(0, idx_t) * sc for c in ids} if self.cov_mode == "lowrank" else {}
            d_sub = int(idx_t.numel())
        else:
            idx_t = None
            sc = 1.0
            s1_sub, g_xx_sub, g_xt_sub, factors_sub = self._s1, self._g_xx, self._g_xt, self._factors
            d_sub = self.feat_dim

        scale_dim = dims[-1] if (self.scale_cca_reg_by_dim and len(kept) > 1) else None
        n_bar, mean_x, g_full, g_cca, sigma_w, raw_means, spill, pr_w = _solve_spill_projection(
            ids, self._total, self._n, s1_sub, g_xx_sub, g_xt_sub, self._g_tt, self._sum_t,
            d_sub, self.reg_eps, self.energy_threshold, self.gamma, self.max_r_perp,
            self.adaptive_cca_reg,
            scale_eps_by_layer_dim=scale_dim, cca_eps=self.cca_eps, cca_eps_rel=self.cca_eps_rel,
        )
        self.last_r = int(g_cca.shape[1])
        self.last_r_perp = int(g_full.shape[1] - g_cca.shape[1])
        self.last_spill = spill
        self.last_pr_w = pr_w
        sh = _adaptive_shrink(n_bar, self.shrink)
        self.last_shrink = sh

        r = int(g_full.shape[1])
        eye = torch.eye(r, dtype=torch.double)
        w_pool = g_full.T @ sigma_w @ g_full
        w_pool = 0.5 * (w_pool + w_pool.T)
        mus, invs = [], []
        for idx_c, c in enumerate(ids):
            n_c = self._n[c]
            if self.cov_mode == "exact":
                sc_mat = (g_full.T @ self._exact_scatter(c, idx_t, sc) @ g_full) / max(n_c - 1, 1)
            else:
                b_c = factors_sub[c].double()
                if b_c.shape[1] > 0:
                    wb = g_full.T @ b_c
                    sc_mat = (wb @ wb.T) / max(n_c - 1, 1)
                else:
                    sc_mat = torch.zeros(r, r, dtype=torch.double)
            sig = (1.0 - sh) * sc_mat + sh * w_pool
            sig = 0.5 * (sig + sig.T) + self.ridge * float(torch.trace(sig)) / max(r, 1) * eye
            chol = torch.linalg.cholesky(sig)
            invs.append(torch.cholesky_inverse(chol))
            mus.append((raw_means[idx_c] - mean_x) @ g_full)

        qda = (torch.stack(mus), torch.stack(invs))
        self._cache = (mean_x, g_full, qda, g_cca, idx_t, sc)

        if self.text_logit_weight > 0.0 and self.text_embeddings is not None:
            txt_proto_cca, eff_w, r2_loo, ang_margin = _fit_text_ridge_stats(
                ids, self.text_embeddings, raw_means, mean_x, g_cca,
                self.text_logit_weight, self.text_logit_gate, n_bar,
            )
            self.last_text_r2_loo = round(r2_loo, 4)
            self.last_text_margin = round(ang_margin, 4)
            self.last_text_w = round(eff_w, 4)
            self._txt_cache = (txt_proto_cca, eff_w)
        else:
            self.last_text_r2_loo = 0.0
            self.last_text_margin = 0.0
            self.last_text_w = 0.0
            self._txt_cache = None
        self._dirty = False

    @torch.no_grad()
    def predict(self, features: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        if not self.class_ids():
            return torch.zeros(features.shape[0], 0, dtype=features.dtype, device=features.device)
        if self._dirty:
            self._refresh()
        mean_x, g_full, (mus, invs), g_cca, idx_t, sc = self._cache
        xf = _flatten_blocks(features.detach().cpu(), layer_dims=self.layer_dims_cfg).double()
        if idx_t is not None:
            xf = xf.index_select(1, idx_t) * sc
        zc = xf - mean_x
        score = _quad_loglik(zc @ g_full, mus, invs, chunk=chunk)
        if self.text_logit_weight > 0.0 and self._txt_cache is not None and score.numel() > 0:
            txt_proto_cca, eff_w = self._txt_cache
            score = _fuse_text_logits(score, zc, g_cca, txt_proto_cca, eff_w)
        return score.to(device=features.device, dtype=features.dtype)
