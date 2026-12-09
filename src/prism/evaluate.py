"""End-to-end CIL evaluation runner and Markdown/JSON report formatter for PRISM."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .backbones import (
    extract_features,
    load_hf_openai_clip,
    load_open_clip_as_hf,
)
from .classifier import PRISM
from .datasets import (
    DEFAULT_INCREMENTS,
    build_cil_datasets,
    ensure_lamda_archive,
    make_cil_splits,
)
from .phase1 import PRISMLoRAConfig, adapt_first_session, detach_prism_lora


@torch.no_grad()
def evaluate_cil_stream(
    model: PRISM,
    tr_splits: Sequence[torch.Tensor],
    tr_labels: Sequence[torch.Tensor],
    te_splits: Sequence[torch.Tensor],
    te_labels: Sequence[torch.Tensor],
    text_feats: torch.Tensor,
    layer_indices: Sequence[int] = (8, 9, 10, 11),
) -> Dict[str, Any]:
    """Run incremental CIL evaluation across tasks and record subspace, SNR, and gate metrics."""
    mat: List[List[float]] = []
    curve: List[float] = []
    for t in range(len(tr_splits)):
        model.add_task(tr_splits[t], tr_labels[t], text_features=text_feats)
        ids_t = torch.as_tensor(model.class_ids(), dtype=torch.long)
        cor = tot = 0
        row: List[float] = []
        for e in range(t + 1):
            pred = ids_t[model.predict(te_splits[e]).cpu().argmax(dim=-1)]
            yt = te_labels[e].long().cpu()
            ce = int((pred == yt).sum())
            ne = len(yt)
            row.append(round(100.0 * ce / max(ne, 1), 2))
            cor += ce
            tot += ne
        mat.append(row)
        curve.append(round(100.0 * cor / max(tot, 1), 2))

    n_t = len(mat)
    af = round(
        sum(max(mat[t][e] for t in range(e, n_t)) - mat[n_t - 1][e] for e in range(n_t - 1)) / max(n_t - 1, 1),
        2,
    )
    out: Dict[str, Any] = {
        "A_last": curve[-1],
        "A_avg": round(sum(curve) / n_t, 2),
        "AF": af,
        "curve": curve,
        "r_cca": int(model.last_r),
        "r_perp": int(model.last_r_perp),
        "text_r2_loo": float(model.last_text_r2_loo),
        "text_margin": float(model.last_text_margin),
        "text_w": float(model.last_text_w),
        "mem_mb_fp16": model.memory_mb(2),
    }
    if model.last_kept_layers:
        if len(model.last_kept_layers) == 1 and len(model.layer_dims_cfg or ()) == 1:
            last_lbl = layer_indices[-1]
            out["kept_layers"] = [last_lbl if isinstance(last_lbl, str) else int(last_lbl)]
        else:
            out["kept_layers"] = [
                layer_indices[i] if isinstance(layer_indices[i], str) else int(layer_indices[i])
                for i in model.last_kept_layers
            ]
    if model.last_layer_snrs:
        out["layer_snrs"] = [float(v) for v in model.last_layer_snrs]
    return out


def format_markdown_report(result: Dict[str, Any]) -> str:
    cfg = result["config"]
    m = result["metrics"]
    lines = [
        f"### PRISM ({cfg['dataset']}, {result['backbone']}, split={cfg['split']}, mode={cfg['mode']}, phase1={cfg['phase1']}, seed={cfg['seed']})",
        "",
        f"- **Prompt / TTA:** `prompt={cfg['prompt_preset']}`, `tta={cfg['tta']}({cfg['tta_split']})`, `amp={cfg['amp']}`",
        f"- **Timing:** adapt=`{result['adapt_seconds']}s`, extract=`{result['extract_seconds']}s`, classifier=`{result['classifier_seconds']}s`",
        "",
        "| A_last | A_avg | AF | r_cca / r_perp | R2_loo / Margin / w | Kept Layers / SNR | Mem (fp16) |",
        "|---:|---:|---:|---|---|---|---:|",
        (
            f"| **{m['A_last']:.2f}%** | **{m['A_avg']:.2f}%** | {m['AF']:.2f}% | "
            f"{m['r_cca']}/{m['r_perp']} | {m['text_r2_loo']:.3f} / {m['text_margin']:.3f} / {m['text_w']:.3f} | "
            f"{m.get('kept_layers', '-')} {m.get('layer_snrs', '')} | {m['mem_mb_fp16']:.2f} MB |"
        ),
        "",
        f"- **Task Curve (%):** `{m['curve']}`",
    ]
    return "\n".join(lines) + "\n"


def run_cil_experiment(
    dataset: str,
    root: str,
    *,
    archive: Optional[str] = None,
    backend: str = "openai",
    openclip_pretrained: str = "laion400m_e32",
    split: str = "test",
    seed: int = 1993,
    initial_increment: Optional[int] = None,
    increment: Optional[int] = None,
    val_frac: float = 0.15,
    mode: str = "hybrid",
    layers: Optional[Sequence[int]] = None,
    phase1: str = "prism_lora",
    prompt_preset: str = "clip_auto",
    tta: str = "none",
    tta_split: str = "both",
    layer_snr_thresh: float = 0.25,
    text_logit_weight: float = 0.20,
    text_logit_gate: str = "joint",
    cca_eps: str = "relative",
    rank_k: int = 16,
    batch_size: int = 128,
    adapt_batch_size: int = 64,
    num_workers: int = 2,
    amp: bool = False,
    device: Optional[str] = None,
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full Phase-1 + Phase-2 PRISM pipeline on a CIL benchmark."""
    if phase1 not in ("prism_lora", "frozen"):
        raise ValueError(f"Unknown phase1 mode {phase1!r}; expected 'prism_lora' or 'frozen'")
    if tta_split not in ("both", "test"):
        raise ValueError(f"Unknown tta_split {tta_split!r}; expected 'both' or 'test'")

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    data_root = ensure_lamda_archive(archive, root) if (archive and dataset != "cifar100") else root
    inc = int(increment if increment is not None else DEFAULT_INCREMENTS.get(dataset, 10))
    init_inc = int(initial_increment if initial_increment is not None else inc)

    if backend == "open_clip_hf":
        clip, oc_pre, oc_mdl, oc_tok = load_open_clip_as_hf("ViT-B-16", pretrained=openclip_pretrained, device=dev)
        fit_ds, ev_ds, _, t0_aug, text_feats, order, t0_classes, workers = build_cil_datasets(
            dataset, data_root, split=split, seed=seed, initial_increment=init_inc,
            val_frac=val_frac, prompt_preset=prompt_preset,
            preprocess=oc_pre, text_model=oc_mdl, tokenizer=oc_tok,
            batch_size=batch_size, num_workers=num_workers,
        )
        del oc_mdl
        backbone_label = f"open_clip({openclip_pretrained})"
    else:
        fit_ds, ev_ds, _, t0_aug, text_feats, order, t0_classes, workers = build_cil_datasets(
            dataset, data_root, split=split, seed=seed, initial_increment=init_inc,
            val_frac=val_frac, prompt_preset=prompt_preset,
            batch_size=batch_size, num_workers=num_workers,
        )
        clip = load_hf_openai_clip("openai/clip-vit-base-patch16", device=dev)
        backbone_label = "openai ViT-B/16"

    txt = F.normalize(text_feats.float().cpu(), dim=-1)
    t_ad = time.time()
    if phase1 == "prism_lora":
        info = adapt_first_session(
            clip, t0_aug, t0_classes, text_features=text_feats, device=dev,
            cfg=PRISMLoRAConfig(), batch_size=adapt_batch_size, seed=seed, num_workers=workers, amp=amp,
        )
    else:
        detach_prism_lora(clip, merge=False)
        info = {"trainable_params": 0, "inference_extra_params": 0, "final_loss": 0.0}
    adapt_s = round(time.time() - t_ad, 1)

    if layers is None:
        eff_layers: Tuple[int, ...] = (9, 10, 11) if mode == "spatial_depth" else (8, 9, 10, 11)
    else:
        eff_layers = tuple(int(v) for v in layers)

    t_ex = time.time()
    tr_tta = tta if tta_split == "both" else "none"
    x_tr, y_tr, layer_dims = extract_features(
        clip, fit_ds, mode=mode, layer_indices=eff_layers, device=dev,
        batch_size=batch_size, num_workers=workers, tta=tr_tta, amp=amp,
    )
    x_te, y_te, _ = extract_features(
        clip, ev_ds, mode=mode, layer_indices=eff_layers, device=dev,
        batch_size=batch_size, num_workers=workers, tta=tta, amp=amp,
    )
    extract_s = round(time.time() - t_ex, 1)

    num_classes = len(order)
    tr_sp = make_cil_splits(y_tr.tolist(), num_classes, order, init_inc, inc, allow_partial_last=True)
    te_sp = make_cil_splits(y_te.tolist(), num_classes, order, init_inc, inc, allow_partial_last=True)
    tr_x = [x_tr[idx] for idx in tr_sp.task_indices]
    tr_y = [y_tr[idx] for idx in tr_sp.task_indices]
    te_x = [x_te[idx] for idx in te_sp.task_indices]
    te_y = [y_te[idx] for idx in te_sp.task_indices]

    t_cls = time.time()
    clf = PRISM(
        feat_dim=int(sum(layer_dims)),
        layer_dims=layer_dims,
        rank_k=rank_k,
        layer_snr_thresh=layer_snr_thresh,
        text_logit_weight=text_logit_weight,
        text_logit_gate=text_logit_gate,
        text_embeddings=txt,
        cca_eps=cca_eps,
    )
    kept_labels: Sequence[Any] = ("patch", *eff_layers) if mode == "spatial_depth" else eff_layers
    metrics = evaluate_cil_stream(clf, tr_x, tr_y, te_x, te_y, txt, layer_indices=kept_labels)
    cls_s = round(time.time() - t_cls, 1)

    result: Dict[str, Any] = {
        "backbone": backbone_label,
        "config": {
            "dataset": dataset, "split": split, "seed": seed,
            "initial_increment": init_inc, "increment": inc,
            "mode": mode, "layers": list(eff_layers), "phase1": phase1,
            "prompt_preset": prompt_preset, "tta": tta, "tta_split": tta_split,
            "layer_snr_thresh": layer_snr_thresh, "text_logit_weight": text_logit_weight,
            "text_logit_gate": text_logit_gate, "cca_eps": cca_eps, "rank_k": rank_k, "amp": amp,
        },
        "phase1_info": info,
        "adapt_seconds": adapt_s,
        "extract_seconds": extract_s,
        "classifier_seconds": cls_s,
        "metrics": metrics,
    }
    if out_dir:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        stem = f"prism_{dataset}_{split}_{mode}_{phase1}_s{seed}"
        (od / f"{stem}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (od / f"{stem}.md").write_text(format_markdown_report(result), encoding="utf-8")
    return result
