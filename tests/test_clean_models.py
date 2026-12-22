"""Unit, contract, gradient, and zero-Ultralytics compliance tests for clean-room models."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
import torch

from debrailler_train import assert_no_ultralytics
from debrailler_train.clean_export import build_export_module, expected_output_shape
from debrailler_train.clean_hybrid import CleanHybridReader
from debrailler_train.clean_loss import AnchorFreeDetectionLoss, CleanFactorizedDetectionLoss
from debrailler_train.clean_rtmdet import CleanRTMDetS
from debrailler_train.clean_yolox import CleanYOLOX
from debrailler_train.losses import bits_loss, focal_heatmap_loss

ROOT = Path(__file__).resolve().parents[1]
CLEAN_INIT = Path(os.environ.get("DEBRAILLER_INIT_DIR", ROOT / "data/clean-init"))


@pytest.mark.parametrize("module", ["ultralytics", "ultralytics.models"])
def test_ultralytics_guard(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "ultralytics_extra", object())
    assert_no_ultralytics()
    monkeypatch.setitem(sys.modules, module, object())
    with pytest.raises(RuntimeError, match="Forbidden Ultralytics"):
        assert_no_ultralytics()


def test_zero_ultralytics_ast_repo_wide() -> None:
    """No Python file in debrailler-research may import ultralytics."""
    bad = []
    for py in sorted(ROOT.rglob("*.py")):
        if ".venv" in py.parts or "build" in py.parts:
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ultralytics" or alias.name.startswith("ultralytics."):
                        bad.append((str(py.relative_to(ROOT)), alias.name))
            elif isinstance(node, ast.ImportFrom) and node.module and (
                node.module == "ultralytics" or node.module.startswith("ultralytics.")
            ):
                bad.append((str(py.relative_to(ROOT)), node.module))
    assert not bad, f"Forbidden Ultralytics imports found: {bad}"


def test_zero_ultralytics_full_training_and_eval_stack() -> None:
    import debrailler_eval.natural_region as nr
    import debrailler_train.clean_hybrid_train  # noqa: F401
    import debrailler_train.clean_light_train  # noqa: F401
    import debrailler_train.natural_region_train  # noqa: F401
    import debrailler_train.natural_stage2_train as ns2

    m_s1 = nr.make_region_model(arch="clean_rtmdet_s")
    m_s1_yx = nr.make_region_model(arch="clean_yolox_s")
    m_fact = ns2.make_stage2_model("factorized", pretrained=False, clean=True, backbone="clean_rtmdet_s")
    m_hyb = ns2.make_stage2_model("hybrid", pretrained=False, clean=True, backbone="mobilenetv4_conv_medium")
    assert m_s1 is not None and m_s1_yx is not None and m_fact is not None and m_hyb is not None
    assert_no_ultralytics()


@pytest.mark.parametrize(
    "role,backbone,shape,expected",
    [
        ("printed", "mobilenetv4_conv_medium", (1, 3, 1024, 1024), (1, 9, 256, 256)),
        ("hybrid", "mobilenetv4_conv_medium", (1, 3, 160, 512), (1, 9, 40, 128)),
        ("stage1", "clean_rtmdet_s", (1, 3, 960, 960), (1, 5, 18900)),
        ("stage1", "clean_rtmdet_s", (1, 3, 1280, 1280), (1, 5, 33600)),
        ("factorized", "clean_rtmdet_s", (1, 3, 256, 640), (1, 11, 3360)),
    ],
)
def test_exact_tensor_contracts(
    role: str, backbone: str, shape: tuple[int, int, int, int], expected: tuple[int, ...]
) -> None:
    model = build_export_module(role, backbone=backbone)
    with torch.inference_mode():
        x = torch.rand(shape, generator=torch.Generator().manual_seed(7))
        y = model(x)
    assert tuple(y.shape) == expected == expected_output_shape(role, shape)
    assert torch.isfinite(y).all()
    probs = y if role in ("printed", "hybrid") else y[:, 4:, :]
    assert probs.min() >= 0.0 and probs.max() <= 1.0
    assert_no_ultralytics()


def test_stage1_torchscript_dynamic_960_and_1280() -> None:
    for bb in ("clean_rtmdet_s", "cspdarknet_s"):
        model = build_export_module("stage1", backbone=bb)
        with torch.inference_mode():
            sample = torch.zeros(1, 3, 960, 960)
            model(sample)
            traced = torch.jit.trace(model, sample, check_trace=False)
            for sz, n_anchors in ((960, 18900), (1280, 33600)):
                rgb = torch.rand(1, 3, sz, sz, generator=torch.Generator().manual_seed(sz))
                eager_out = model(rgb)
                traced_out = traced(rgb)
                assert tuple(eager_out.shape) == (1, 5, n_anchors)
                torch.testing.assert_close(traced_out, eager_out)
    assert_no_ultralytics()


def test_clean_light_rtmdet_contract() -> None:
    from debrailler_train.clean_rtmdet import SPPBottleneck

    model = CleanRTMDetS(nc=63).eval()
    with torch.inference_mode():
        decoded, raw = model(torch.zeros(1, 3, 1024, 1024))
    assert tuple(decoded.shape) == (1, 67, 21504)
    assert len(raw[0]) == 3 and len(raw[1]) == 3

    # Verify ANE-friendly chained 5x5 SPPBottleneck is bit-identical to parallel (5, 9, 13) MaxPool2d
    spp = SPPBottleneck(64, 64).eval()
    x = torch.randn(1, 64, 8, 20, generator=torch.Generator().manual_seed(99)) - 1.5
    with torch.inference_mode():
        y_chained = spp(x)
        h = spp.conv1(x)
        y_parallel = spp.conv2(
            torch.cat(
                [h, torch.nn.functional.max_pool2d(h, 5, 1, 2), torch.nn.functional.max_pool2d(h, 9, 1, 4), torch.nn.functional.max_pool2d(h, 13, 1, 6)],
                dim=1,
            )
        )
    assert torch.equal(y_chained, y_parallel)
    assert_no_ultralytics()


@pytest.mark.parametrize("backbone", ("mobilenetv4_conv_medium", "cspdarknet_s"))
def test_clean_hybrid_backbones_shapes(backbone: str) -> None:
    model = CleanHybridReader(backbone=backbone).eval()
    with torch.inference_mode():
        out_doc = model(torch.zeros(1, 3, 256, 256))
        out_s2 = model(torch.zeros(1, 3, 160, 512))
    assert tuple(out_doc.shape) == (1, 9, 64, 64)
    assert tuple(out_s2.shape) == (1, 9, 40, 128)
    assert_no_ultralytics()


def test_manifest_and_offline_init_weights() -> None:
    manifest_path = CLEAN_INIT / "MANIFEST.json"
    if not manifest_path.exists():
        pytest.skip("Run scripts/download_init_weights.py to verify pinned init weights")
    manifest = json.loads(manifest_path.read_text())
    for name, entry in manifest["artifacts"].items():
        path = CLEAN_INIT / entry["filename"]
        assert path.is_file(), f"Missing pinned init artifact {name}: {path}"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]

    if "rtmdet_s" in manifest["artifacts"]:
        rtm_entry = manifest["artifacts"]["rtmdet_s"]
        rtm = CleanRTMDetS(nc=1).eval()
        m_rtm, tot_rtm = rtm.load_rtmdet_coco(
            CLEAN_INIT / rtm_entry["filename"],
            expected_sha256=rtm_entry["sha256"],
        )
        assert m_rtm == 500, f"Expected 500 matched tensors from RTMDet-s, got {m_rtm}/{tot_rtm}"

    if "mobilenetv4_conv_medium" in manifest["artifacts"]:
        entry = manifest["artifacts"]["mobilenetv4_conv_medium"]
        hyb = CleanHybridReader(
            "mobilenetv4_conv_medium",
            init=CLEAN_INIT / entry["filename"],
            expected_sha256=entry["sha256"],
        )
        assert tuple(hyb(torch.zeros(1, 3, 128, 128)).shape) == (1, 9, 32, 32)
    assert_no_ultralytics()


def test_gradient_smoke_stage1_and_light63() -> None:
    torch.manual_seed(11)
    model = CleanRTMDetS(nc=1).train()
    loss_fn = AnchorFreeDetectionLoss(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "img": torch.rand(2, 3, 128, 128),
        "bboxes": torch.tensor([[0.5, 0.5, 0.35, 0.25]], dtype=torch.float32),
        "cls": torch.tensor([[0.0]], dtype=torch.float32),
        "batch_idx": torch.tensor([0], dtype=torch.long),
    }
    losses = []
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        vec, _ = loss_fn(model(batch["img"]), batch)
        loss = vec.sum()
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0], f"Stage-1 loss did not decrease: {losses}"

    model63 = CleanRTMDetS(nc=63).train()
    loss63 = AnchorFreeDetectionLoss(model63)
    opt63 = torch.optim.AdamW(model63.parameters(), lr=1e-3)
    batch63 = {
        "img": torch.rand(1, 3, 128, 128),
        "bboxes": torch.tensor([[0.25, 0.25, 0.2, 0.2], [0.75, 0.75, 0.2, 0.2]], dtype=torch.float32),
        "cls": torch.tensor([[5.0], [42.0]], dtype=torch.float32),
        "batch_idx": torch.tensor([0, 0], dtype=torch.long),
        "ignore": [torch.tensor([[0.0, 0.0, 64.0, 64.0]], dtype=torch.float32)],
    }
    losses63 = []
    for _ in range(4):
        opt63.zero_grad(set_to_none=True)
        vec, _ = loss63(model63(batch63["img"]), batch63)
        loss = vec.sum()
        assert torch.isfinite(loss)
        loss.backward()
        opt63.step()
        losses63.append(float(loss.detach()))
    assert losses63[-1] < losses63[0], f"nc=63 loss did not decrease: {losses63}"
    assert_no_ultralytics()


def test_gradient_smoke_factorized() -> None:
    torch.manual_seed(17)
    model = CleanRTMDetS(nc=7).train()
    loss_fn = CleanFactorizedDetectionLoss(model, bit_weight=2.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = {
        "img": torch.rand(2, 3, 128, 256),
        "bboxes": torch.tensor([[0.3, 0.5, 0.12, 0.35], [0.6, 0.5, 0.12, 0.35]], dtype=torch.float32),
        "cls": torch.tensor([[0.0], [0.0]], dtype=torch.float32),
        "batch_idx": torch.tensor([0, 1], dtype=torch.long),
        "bits": torch.tensor([[1, 0, 1, 0, 1, 0], [0, 1, 1, 1, 0, 1]], dtype=torch.float32),
    }
    losses = []
    bit_losses = []
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        vec, items = loss_fn(model(batch["img"]), batch)
        loss = vec.sum()
        assert torch.isfinite(loss) and vec.shape == (4,)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
        bit_losses.append(float(items["bit_loss"]))
    assert losses[-1] < losses[0], f"Factorized total loss did not decrease: {losses}"
    assert bit_losses[-1] < bit_losses[0], f"Factorized bit loss did not decrease: {bit_losses}"
    assert_no_ultralytics()


@pytest.mark.parametrize("backbone", ("mobilenetv4_conv_medium", "cspdarknet_s"))
def test_gradient_smoke_hybrid(backbone: str) -> None:
    torch.manual_seed(23)
    model = CleanHybridReader(backbone=backbone).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rgb = torch.rand(2, 3, 128, 128)
    heat = torch.zeros(2, 3, 32, 32)
    heat[:, :, 16, 16] = 1.0
    hmask = torch.ones(2, 3, 32, 32)
    bits = torch.zeros(2, 6, 32, 32)
    bits[:, [0, 2, 4], 16, 16] = 1.0
    bmask = torch.zeros(2, 32, 32)
    bmask[:, 16, 16] = 1.0

    losses = []
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        logits = model(rgb)
        loss = focal_heatmap_loss(logits[:, :3], heat, hmask).sum() + 2.0 * bits_loss(logits[:, 3:], bits, bmask)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0], f"Hybrid ({backbone}) loss did not decrease: {losses}"
    assert_no_ultralytics()
