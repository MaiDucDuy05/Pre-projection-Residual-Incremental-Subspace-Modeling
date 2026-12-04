"""Phase 1: Geometry-Preserving First-Session LoRA for PRISM (CLIP ViT-B/16)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .backbones import encode_image, vision_hidden_dim, vision_layers, vision_proj_dim


@dataclass
class PRISMLoRAConfig:
    """Configuration for Geometry-Preserving First-Session LoRA Adaptation in PRISM."""

    targets: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
    rank: int = 4
    alpha: float = 8.0
    num_layers: int = 12
    lr: float = 1e-4
    head_lr: float = 5e-3
    epochs: int = 10
    weight_decay: float = 0.0
    logit_scale: float = 20.0
    init_head: str = "text"
    disp_weight: float = 1.0
    kurt_weight: float = 0.05
    kurt_top_k: int = 8
    ema_momentum: float = 0.9
    pre_projection: bool = False


class PRISMLoRALinear(nn.Module):
    """Low-rank residual wrapper supporting exact O(r^2 d) Frobenius displacement & 0-overhead merge."""

    def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.scaling = float(alpha) / float(rank)
        out_f, in_f = base.weight.shape
        device, dtype = base.weight.device, torch.float32
        with torch.no_grad():
            w0_sq = float(base.weight.detach().float().pow(2).sum().clamp_min(1e-8))
        self.register_buffer("w0_norm_sq", torch.tensor(w0_sq, device=device, dtype=dtype))
        self.lora_a = nn.Parameter(torch.empty(self.rank, in_f, device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros(out_f, self.rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))

    def rel_disp_sq(self) -> torch.Tensor:
        """Exact relative squared Frobenius displacement ``||DeltaW||_F^2 / ||W_0||_F^2`` in ``O(r^2 d)``."""
        bt_b = self.lora_b.T @ self.lora_b
        a_at = self.lora_a @ self.lora_a.T
        disp_sq = (self.scaling * self.scaling) * (bt_b * a_at).sum()
        return disp_sq / self.w0_norm_sq

    def effective_weight(self) -> torch.Tensor:
        return self.base.weight.detach().float() + self.scaling * (self.lora_b @ self.lora_a)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scaling
        return base_out + delta.to(dtype=x.dtype)

    @torch.no_grad()
    def merge_into_base(self) -> nn.Linear:
        self.base.weight.copy_(self.effective_weight().to(dtype=self.base.weight.dtype))
        return self.base


class _EMAClassMeans:
    """Running EMA class centroids for shift-invariant Session-0 residual geometry."""

    def __init__(self, num_classes: int, feat_dim: int, device: str, momentum: float = 0.9) -> None:
        self.means = torch.zeros(int(num_classes), int(feat_dim), device=device, dtype=torch.float32)
        self.seen = torch.zeros(int(num_classes), device=device, dtype=torch.bool)
        self.momentum = float(momentum)

    def residuals(self, feats: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            f_det = feats.detach().float()
            for c in labels.unique():
                ci = int(c.item())
                m = f_det[labels == ci].mean(dim=0)
                if not self.seen[ci]:
                    self.means[ci].copy_(m)
                    self.seen[ci] = True
                else:
                    self.means[ci].mul_(self.momentum).add_(m, alpha=1.0 - self.momentum)
        return feats.float() - self.means[labels].detach()


def pc_kurtosis_loss(res: torch.Tensor, top_k: int = 8, eps: float = 1e-6) -> torch.Tensor:
    """Rotation-invariant top-k principal-component Smooth-L1 kurtosis loss toward Gaussian 3.0."""
    zero = res.new_tensor(0.0, dtype=torch.float32)
    if res.shape[0] < 4:
        return zero
    k = min(int(top_k), int(res.shape[0]) - 1, int(res.shape[1]))
    if k < 1:
        return zero
    with torch.no_grad():
        r64 = res.detach().double()
        evals, evecs = torch.linalg.eigh(r64 @ r64.T)
        top_ev = evals[-k:]
        pos = top_ev > 1e-8
        if not bool(pos.any()):
            return zero
        vk = (r64.T @ evecs[:, -k:][:, pos] / top_ev[pos].sqrt()).float()
    proj = res @ vk
    std = proj.pow(2).mean(dim=0, keepdim=True).add(max(1e-5, eps)).sqrt()
    m4 = (proj / std).pow(4).mean(dim=0)
    return F.smooth_l1_loss(m4, torch.full_like(m4, 3.0), beta=2.0)


def _iter_block_targets(layer: nn.Module, targets: Tuple[str, ...]):
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        attn = getattr(layer, "attn", None)
    mlp = getattr(layer, "mlp", None)
    fc1_attr = "fc1" if (mlp is not None and hasattr(mlp, "fc1")) else "c_fc"
    fc2_attr = "fc2" if (mlp is not None and hasattr(mlp, "fc2")) else "c_proj"
    mapping = {
        "q_proj": (attn, "q_proj"),
        "k_proj": (attn, "k_proj"),
        "v_proj": (attn, "v_proj"),
        "out_proj": (attn, "out_proj"),
        "fc1": (mlp, fc1_attr),
        "fc2": (mlp, fc2_attr),
    }
    for name in targets:
        parent, attr = mapping[name]
        if parent is not None and hasattr(parent, attr):
            yield parent, attr, getattr(parent, attr)


def detach_prism_lora(clip_model: nn.Module, merge: bool = False) -> None:
    """Remove all ``PRISMLoRALinear`` wrappers, optionally merging deltas algebraically into base layers."""
    all_targets = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
    for layer in vision_layers(clip_model):
        for parent, attr, mod in _iter_block_targets(layer, all_targets):
            if isinstance(mod, PRISMLoRALinear):
                setattr(parent, attr, mod.merge_into_base() if merge else mod.base)
    for p in clip_model.parameters():
        p.requires_grad_(False)


def attach_prism_lora(clip_model: nn.Module, cfg: Optional[PRISMLoRAConfig] = None) -> Dict[str, Any]:
    """Attach ``PRISMLoRALinear`` adapters to the last ``cfg.num_layers`` ViT blocks."""
    cfg = cfg or PRISMLoRAConfig()
    detach_prism_lora(clip_model, merge=False)
    layers = vision_layers(clip_model)
    n = min(int(cfg.num_layers), len(layers))
    params: List[nn.Parameter] = []
    mods: List[PRISMLoRALinear] = []
    for layer in layers[len(layers) - n :]:
        for parent, attr, mod in _iter_block_targets(layer, cfg.targets):
            wrapped = PRISMLoRALinear(mod, rank=cfg.rank, alpha=cfg.alpha)
            setattr(parent, attr, wrapped)
            params.extend([wrapped.lora_a, wrapped.lora_b])
            mods.append(wrapped)
    return {
        "params": params,
        "modules": mods,
        "trainable_params": sum(p.numel() for p in params),
        "inference_extra_params": 0,
    }


def adapt_first_session(
    clip_model: nn.Module,
    task0_dataset,
    class_ids: Iterable[int],
    text_features: Optional[torch.Tensor] = None,
    device: str = "cuda",
    cfg: Optional[PRISMLoRAConfig] = None,
    batch_size: int = 64,
    seed: int = 1993,
    num_workers: int = 2,
    amp: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train PRISM Phase-1 LoRA solely on Task 0, then merge into base weights and freeze forever (0% drift)."""
    cfg = cfg or PRISMLoRAConfig()
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    attached = attach_prism_lora(clip_model, cfg)
    params: List[nn.Parameter] = attached["params"]
    disp_mods: List[PRISMLoRALinear] = attached["modules"]
    n_params = int(attached["trainable_params"])
    if not params:
        return {"trainable_params": 0, "inference_extra_params": 0, "final_loss": 0.0}

    class_list = [int(c) for c in class_ids]
    label_map = {c: i for i, c in enumerate(class_list)}
    feat_dim = vision_hidden_dim(clip_model) if cfg.pre_projection else vision_proj_dim(clip_model)
    head = nn.Parameter(torch.empty(len(class_list), feat_dim, device=device, dtype=torch.float32))
    if not cfg.pre_projection and cfg.init_head == "text" and text_features is not None:
        with torch.no_grad():
            head.copy_(F.normalize(text_features[class_list].float().to(device), dim=-1))
    else:
        nn.init.xavier_uniform_(head)

    ema_means = _EMAClassMeans(len(class_list), feat_dim, device=device, momentum=cfg.ema_momentum) if cfg.kurt_weight > 0.0 else None
    opt = torch.optim.AdamW(
        [{"params": params, "lr": cfg.lr}, {"params": [head], "lr": cfg.head_lr}],
        weight_decay=cfg.weight_decay,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(cfg.epochs)))
    gen = torch.Generator().manual_seed(int(seed))
    loader = DataLoader(task0_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=gen)

    clip_model.eval()
    last_loss = 0.0
    for ep in range(int(cfg.epochs)):
        tot, cnt = 0.0, 0
        for imgs, labels in loader:
            imgs = imgs.to(device)
            y = torch.tensor([label_map[int(t)] for t in labels], dtype=torch.long, device=device)
            feats = encode_image(clip_model, imgs, normalize=True, pre_projection=cfg.pre_projection, amp=amp)
            logits = float(cfg.logit_scale) * (feats @ F.normalize(head, dim=-1).t())
            loss = F.cross_entropy(logits, y)
            if ema_means is not None:
                res = ema_means.residuals(feats, y)
                loss = loss + float(cfg.kurt_weight) * pc_kurtosis_loss(res, top_k=cfg.kurt_top_k)
            if disp_mods and cfg.disp_weight > 0.0:
                disp_reg = sum(m.rel_disp_sq() for m in disp_mods) / float(len(disp_mods))
                loss = loss + float(cfg.disp_weight) * disp_reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * imgs.size(0)
            cnt += imgs.size(0)
        sched.step()
        last_loss = tot / max(1, cnt)
        if verbose and (ep == 0 or ep + 1 == int(cfg.epochs)):
            print(f"  [PRISM-Phase1] epoch {ep + 1}/{cfg.epochs} loss={last_loss:.4f} params={n_params}", flush=True)

    detach_prism_lora(clip_model, merge=True)
    clip_model.eval()
    return {"trainable_params": n_params, "inference_extra_params": 0, "final_loss": last_loss}
