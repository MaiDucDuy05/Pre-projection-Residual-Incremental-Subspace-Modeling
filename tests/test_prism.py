"""Unit, numerical-equivalence, and end-to-end tests for PRISM."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pytest
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset
from transformers import CLIPConfig, CLIPModel

from prism import (
    PRISM,
    PRISMLoRAConfig,
    adapt_first_session,
    attach_prism_lora,
    detach_prism_lora,
    evaluate_cil_stream,
    extract_features,
    make_cil_splits,
)
from prism.prompts import IMAGENET_1K_EXTRA_WNID_TO_NAME, IMAGENET_R_WNID_TO_NAME


def _make_tiny_hf_clip() -> CLIPModel:
    cfg = CLIPConfig(
        vision_config=dict(
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=6,
            num_attention_heads=4,
            image_size=32,
            patch_size=8,
            projection_dim=16,
        ),
        text_config=dict(
            hidden_size=24,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            vocab_size=64,
            max_position_embeddings=8,
            projection_dim=16,
        ),
        projection_dim=16,
    )
    model = CLIPModel(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _make_clustered_stream(
    seed: int, n_classes: int, dims: Tuple[int, ...], n_per: int = 16
) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    m = len(dims)
    dt = dims[0]
    txt = F.normalize(torch.randn(n_classes, dt, generator=g), dim=-1)
    xs_blocks = [[] for _ in range(m)]
    ys = []
    for c in range(n_classes):
        for bi, di in enumerate(dims):
            proto = torch.randn(1, di, generator=g)
            if di == dt:
                proto = F.normalize(0.7 * txt[c : c + 1] + 0.3 * proto, dim=-1)
            pts = F.normalize(proto + 0.28 * torch.randn(n_per, di, generator=g), dim=-1)
            xs_blocks[bi].append(pts)
        ys.append(torch.full((n_per,), c, dtype=torch.long))
    x = torch.cat([torch.cat(b, dim=0) for b in xs_blocks], dim=1)
    y = torch.cat(ys, dim=0)
    x_tr, y_tr = x[0::2], y[0::2]
    x_te, y_te = x[1::2], y[1::2]
    tr_splits = [x_tr[y_tr < n_classes // 2], x_tr[y_tr >= n_classes // 2]]
    tr_labs = [y_tr[y_tr < n_classes // 2], y_tr[y_tr >= n_classes // 2]]
    return tr_splits, tr_labs, x_te, y_te, txt


def test_exact_equivalence_vs_edca_single_layer_preproj() -> None:
    pytest.importorskip("edca_rescqda")
    from edca_rescqda.classifiers import SpillResCQDA

    tr_s, tr_y, x_te, _, txt = _make_clustered_stream(seed=11, n_classes=6, dims=(64,), n_per=32)
    ref = SpillResCQDA(64, perp_basis="b_clean", text_logit_weight=0.20, text_logit_gate="loo", text_embeddings=txt)
    ours = PRISM(64, layer_dims=(64,), cov_mode="auto", text_logit_weight=0.20, text_logit_gate="loo", text_embeddings=txt)
    assert ours.cov_mode == "exact"

    for xt, yt in zip(tr_s, tr_y):
        ref.add_task(xt, yt)
        ours.add_task(xt, yt)

    p_ref = ref.predict(x_te)
    p_ours = ours.predict(x_te)
    assert torch.allclose(p_ours, p_ref, atol=1e-5, rtol=1e-5)
    assert ours.last_r == ref.last_r and ours.last_r_perp == ref.last_r_perp


def test_exact_equivalence_vs_edca_hybrid_multilayer() -> None:
    pytest.importorskip("edca_rescqda")
    from edca_rescqda.multilayer import MultiLayerLRResCQDA

    dims = (32, 32, 32, 48)
    d_tot = sum(dims)
    tr_s, tr_y, x_te, _, txt = _make_clustered_stream(seed=22, n_classes=6, dims=dims, n_per=32)
    ref = MultiLayerLRResCQDA(
        d_tot, rank_k=8, layer_dims=dims, perp_basis="b_clean",
        scale_cca_reg_by_dim=True, layer_snr_thresh=0.25,
        text_logit_weight=0.20, text_logit_gate="margin", text_embeddings=txt,
    )
    ours = PRISM(
        d_tot, layer_dims=dims, cov_mode="auto", rank_k=8,
        scale_cca_reg_by_dim=True, layer_snr_thresh=0.25,
        text_logit_weight=0.20, text_logit_gate="margin", text_embeddings=txt,
    )
    assert ours.cov_mode == "lowrank"

    for xt, yt in zip(tr_s, tr_y):
        ref.add_task(xt, yt)
        ours.add_task(xt, yt)

    p_ref = ref.predict(x_te)
    p_ours = ours.predict(x_te)
    assert torch.allclose(p_ours, p_ref, atol=1e-5, rtol=1e-5)
    assert ours.last_kept_layers == ref.last_kept_layers


def test_exact_task_order_invariance_and_rank_bound() -> None:
    d = 128
    k = 6
    tr_s, tr_y, x_te, _, txt = _make_clustered_stream(seed=33, n_classes=k, dims=(d,), n_per=32)
    m_fwd = PRISM(d, layer_dims=(d,), cov_mode="exact", text_logit_weight=0.20, text_logit_gate="joint", text_embeddings=txt)
    m_rev = PRISM(d, layer_dims=(d,), cov_mode="exact", text_logit_weight=0.20, text_logit_gate="joint", text_embeddings=txt)

    for xt, yt in zip(tr_s, tr_y):
        m_fwd.add_task(xt, yt)
    for xt, yt in zip(reversed(tr_s), reversed(tr_y)):
        m_rev.add_task(xt, yt)

    assert torch.allclose(m_fwd.predict(x_te), m_rev.predict(x_te), atol=1e-5, rtol=1e-5)
    assert m_fwd.last_r_perp <= k - 1



def test_cca_eps_relative_order_invariance_and_validation() -> None:
    dims = (32, 32, 32, 48)
    d_tot = sum(dims)
    tr_s, tr_y, x_te, _, txt = _make_clustered_stream(seed=44, n_classes=6, dims=dims, n_per=32)
    kw = dict(layer_dims=dims, rank_k=8, text_logit_weight=0.20, text_logit_gate="joint", text_embeddings=txt, cca_eps="relative")
    m_fwd, m_rev = PRISM(d_tot, **kw), PRISM(d_tot, **kw)
    for xt, yt in zip(tr_s, tr_y):
        m_fwd.add_task(xt, yt)
    for xt, yt in zip(reversed(tr_s), reversed(tr_y)):
        m_rev.add_task(xt, yt)
    assert torch.allclose(m_fwd.predict(x_te), m_rev.predict(x_te), atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        PRISM(d_tot, layer_dims=dims, cca_eps="bogus")


def test_cca_eps_relative_matches_regularized_fisher_subspace() -> None:
    """With label-determined text, relative-eps CCA spans the Fisher subspace of (Sigma_B, Sigma_W + eps I)."""
    from prism.classifier import _solve_spill_projection

    g = torch.Generator().manual_seed(0)
    d, k, n = 64, 8, 10
    mus = 0.3 * torch.randn(k, d, generator=g)
    x = torch.cat([mus[c] + torch.randn(n, d, generator=g) for c in range(k)]).double()
    y = torch.arange(k).repeat_interleave(n)
    t = torch.eye(k, 16, dtype=torch.double)[y]
    ids = list(range(k))
    s1 = {c: x[y == c].sum(0) for c in ids}
    out = _solve_spill_projection(
        ids, len(y), {c: n for c in ids}, s1, x.T @ x, x.T @ t, t.T @ t, t.sum(0), d,
        1e-4, 0.99, 0.0, 0, True, cca_eps="relative", cca_eps_rel=0.1,
    )
    g_cca = out[3]

    means = torch.stack([x[y == c].mean(0) for c in ids])
    xc = x - means[y]
    sw = xc.T @ xc / (len(y) - k)
    diff = means - x.mean(0)
    sb = n * diff.T @ diff / len(y)
    ev, u = torch.linalg.eigh(sw + 0.1 * sw.trace() / d * torch.eye(d, dtype=torch.double))
    wh = u @ torch.diag(ev.rsqrt()) @ u.T
    _, v = torch.linalg.eigh(wh @ sb @ wh)
    fisher = wh @ v.flip(1)[:, : g_cca.shape[1]]
    q_a, _ = torch.linalg.qr(g_cca)
    q_b, _ = torch.linalg.qr(fisher)
    assert float(torch.linalg.svdvals(q_a.T @ q_b).min()) > 0.99


def test_schur_layer_snr_drops_white_noise_block() -> None:
    torch.manual_seed(44)
    k = 6
    n_per = 30
    d = 24
    txt = F.normalize(torch.randn(k, d), dim=-1)
    y = torch.arange(k).repeat_interleave(n_per)
    signal = F.normalize(txt[y] + 0.15 * torch.randn(k * n_per, d), dim=-1)
    noise = F.normalize(torch.randn(k * n_per, d), dim=-1)
    # Block 0 = pure white noise, Block 1 = clean signal, Block 2 = clean signal + orthogonal info
    orth_proto = F.normalize(torch.randn(k, 32), dim=-1)
    blk2 = F.normalize(orth_proto[y] + 0.15 * torch.randn(k * n_per, 32), dim=-1)
    x = torch.cat([noise, signal, blk2], dim=1)

    clf = PRISM(
        feat_dim=d + d + 32,
        layer_dims=(d, d, 32),
        rank_k=8,
        layer_snr_thresh=0.25,
        text_logit_gate="joint",
        text_embeddings=txt,
    )
    clf.add_task(x[y < 3], y[y < 3])
    clf.add_task(x[y >= 3], y[y >= 3])
    logits = clf.predict(x)
    assert torch.isfinite(logits).all()
    assert 0 not in clf.last_kept_layers
    assert (len((d, d, 32)) - 1) in clf.last_kept_layers


def test_phase1_prism_lora_step0_identity_gradients_and_merge() -> None:
    torch.manual_seed(55)
    clip = _make_tiny_hf_clip()
    x_probe = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        ref_out = clip.visual_projection(clip.vision_model(pixel_values=x_probe).pooler_output)

    cfg = PRISMLoRAConfig(num_layers=4, epochs=2, kurt_weight=0.05, disp_weight=1.0)
    info0 = attach_prism_lora(clip, cfg)
    assert info0["trainable_params"] > 0
    assert info0["inference_extra_params"] == 0
    with torch.no_grad():
        step0_out = clip.visual_projection(clip.vision_model(pixel_values=x_probe).pooler_output)
    assert torch.allclose(step0_out, ref_out, atol=1e-5, rtol=1e-5)
    detach_prism_lora(clip, merge=False)

    imgs = torch.randn(16, 3, 32, 32)
    labs = torch.arange(4).repeat_interleave(4)
    ds = TensorDataset(imgs, labs)
    txt = F.normalize(torch.randn(4, 16), dim=-1)
    res = adapt_first_session(clip, ds, class_ids=[0, 1, 2, 3], text_features=txt, device="cpu", cfg=cfg, batch_size=8, seed=55, num_workers=0, verbose=False)
    assert res["inference_extra_params"] == 0
    assert res["final_loss"] > 0.0
    assert all(not p.requires_grad for p in clip.parameters())


def test_end_to_end_tiny_clip_hybrid_and_preproj_with_fivecrop() -> None:
    torch.manual_seed(66)
    clip = _make_tiny_hf_clip()
    imgs = torch.randn(16, 3, 32, 32)
    labs = torch.arange(4).repeat_interleave(4)
    ds = TensorDataset(imgs, labs)
    txt = F.normalize(torch.randn(4, 16), dim=-1)

    x_hyb, y_hyb, dims_hyb = extract_features(clip, ds, mode="hybrid", layer_indices=(3, 4, 5), device="cpu", batch_size=8, num_workers=0, tta="fivecrop")
    assert dims_hyb == (16, 16, 24)
    assert x_hyb.shape == (16, 56)

    x_pre, y_pre, dims_pre = extract_features(clip, ds, mode="preproj", layer_indices=(3, 4, 5), device="cpu", batch_size=8, num_workers=0, tta="flip")
    assert dims_pre == (24,)
    assert x_pre.shape == (16, 24)

    clf = PRISM(feat_dim=sum(dims_hyb), layer_dims=dims_hyb, rank_k=4, layer_snr_thresh=0.0, text_logit_gate="joint", text_embeddings=txt)
    res = evaluate_cil_stream(
        clf,
        [x_hyb[y_hyb < 2], x_hyb[y_hyb >= 2]],
        [y_hyb[y_hyb < 2], y_hyb[y_hyb >= 2]],
        [x_hyb[y_hyb < 2], x_hyb[y_hyb >= 2]],
        [y_hyb[y_hyb < 2], y_hyb[y_hyb >= 2]],
        txt,
        layer_indices=(3, 4, 5),
    )
    assert 0.0 <= res["A_last"] <= 100.0
    assert len(res["curve"]) == 2


def test_default_tta_is_none() -> None:
    import inspect
    from prism.cli import build_parser
    from prism.evaluate import run_cil_experiment
    from prism.tta import make_tta_views, tta_num_views

    assert build_parser().get_default("tta") == "none"
    assert inspect.signature(run_cil_experiment).parameters["tta"].default == "none"
    assert inspect.signature(extract_features).parameters["tta"].default == "none"
    assert inspect.signature(make_tta_views).parameters["mode"].default == "none"
    assert inspect.signature(tta_num_views).parameters["mode"].default == "none"
    assert tta_num_views() == 1
    assert len(make_tta_views(torch.randn(2, 3, 16, 16))) == 1


def test_wnid_dicts_match_reference() -> None:
    pytest.importorskip("edca_rescqda")
    from edca_rescqda import datasets as edca_ds

    assert IMAGENET_R_WNID_TO_NAME == edca_ds.IMAGENET_R_WNID_TO_NAME
    assert IMAGENET_1K_EXTRA_WNID_TO_NAME == edca_ds.IMAGENET_1K_EXTRA_WNID_TO_NAME


def test_real_val_cache_regression() -> None:
    cache = Path(
        "drift-compensation/runs/kaggle/duymai266__g6-val-ml-cache-imr-air-ina-s1993/ml/artifacts/"
        "ml_val_aircraft_lamda_C2_gs_noprl_aug_s1993.pt"
    )
    if not cache.is_file():
        pytest.skip("Optional Kaggle VAL feature cache absent locally")
    d = torch.load(cache, map_location="cpu")
    x_tr, y_tr = d["x_tr"].float(), d["y_tr"].long()
    x_te, y_te = d["x_te"].float(), d["y_te"].long()
    txt = d["text_features"].float()
    order = [int(c) for c in d["order"]]
    tr_sp = make_cil_splits(y_tr.tolist(), len(order), order, 10, 10, allow_partial_last=True)
    te_sp = make_cil_splits(y_te.tolist(), len(order), order, 10, 10, allow_partial_last=True)

    clf = PRISM(
        2048, layer_dims=(512, 512, 512, 512), rank_k=16, layer_snr_thresh=0.25,
        text_logit_weight=0.20, text_logit_gate="joint", text_embeddings=txt,
    )
    res = evaluate_cil_stream(
        clf,
        [x_tr[idx] for idx in tr_sp.task_indices],
        [y_tr[idx] for idx in tr_sp.task_indices],
        [x_te[idx] for idx in te_sp.task_indices],
        [y_te[idx] for idx in te_sp.task_indices],
        txt,
        layer_indices=(8, 9, 10, 11),
    )
    assert abs(res["A_last"] - 67.60) < 1e-2


def test_spatial_depth_mode_tiny_clip_and_fivecrop() -> None:
    from prism.cli import build_parser

    torch.manual_seed(77)
    clip = _make_tiny_hf_clip()
    imgs = torch.randn(16, 3, 32, 32)
    labs = torch.arange(4).repeat_interleave(4)
    ds = TensorDataset(imgs, labs)
    txt = F.normalize(torch.randn(4, 16), dim=-1)

    for tta_mode in ("none", "fivecrop"):
        x_sd, y_sd, dims_sd = extract_features(
            clip, ds, mode="spatial_depth", layer_indices=(3, 4, 5), device="cpu",
            batch_size=8, num_workers=0, tta=tta_mode,
        )
        assert dims_sd == (24, 16, 16, 24)
        assert x_sd.shape == (16, 80)
        assert torch.isfinite(x_sd).all()
        for blk in torch.split(x_sd, list(dims_sd), dim=1):
            assert torch.allclose(blk.norm(dim=-1), torch.ones(16), atol=1e-5)

    clf = PRISM(
        feat_dim=sum(dims_sd), layer_dims=dims_sd, rank_k=4,
        layer_snr_thresh=0.0, text_logit_gate="joint", text_embeddings=txt,
    )
    res = evaluate_cil_stream(
        clf,
        [x_sd[y_sd < 2], x_sd[y_sd >= 2]],
        [y_sd[y_sd < 2], y_sd[y_sd >= 2]],
        [x_sd[y_sd < 2], x_sd[y_sd >= 2]],
        [y_sd[y_sd < 2], y_sd[y_sd >= 2]],
        txt,
        layer_indices=("patch", 3, 4, 5),
    )
    assert res["kept_layers"] == ["patch", 3, 4, 5]
    assert 0.0 <= res["A_last"] <= 100.0

    args = build_parser().parse_args(["--dataset", "aircraft_lamda", "--root", "data", "--mode", "spatial_depth"])
    assert args.mode == "spatial_depth"
    assert args.layers is None
