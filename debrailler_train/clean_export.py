"""Clean-room Core ML FP16 exporter for all four Debrailler production models.

Zero `ultralytics` imports. Preserves the exact Core ML input/output tensor
contracts required by `debrailler-core` and `debrailler-ios`:
  - `printed`:    rgb [1,3,1024,1024] -> probabilities [1,9,256,256] (post-sigmoid)
  - `stage1`:     rgb EnumeratedShapes([1,3,960,960], [1,3,1280,1280]) -> predictions [1,5,N]
  - `factorized`: rgb [1,3,256,640] -> predictions [1,11,3360]
  - `hybrid`:     rgb [1,3,160,512] -> predictions [1,9,40,128] (post-sigmoid)
"""

from __future__ import annotations

import argparse
import hashlib
import re
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from debrailler_train.clean_hybrid import SUPPORTED_BACKBONES, CleanHybridReader
from debrailler_train.clean_rtmdet import CleanRTMDetS
from debrailler_train.clean_yolox import CleanMNV4Detector, CleanYOLOX

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "printed": {
        "shapes": [(1, 3, 1024, 1024)],
        "output_name": "probabilities",
        "size_budget_mib": 16.0,
    },
    "stage1": {
        "shapes": [(1, 3, 960, 960), (1, 3, 1280, 1280)],
        "output_name": "predictions",
        "size_budget_mib": 20.0,
    },
    "factorized": {
        "shapes": [(1, 3, 256, 640)],
        "output_name": "predictions",
        "size_budget_mib": 20.0,
    },
    "hybrid": {
        "shapes": [(1, 3, 160, 512)],
        "output_name": "predictions",
        "size_budget_mib": 16.0,
    },
}


class SigmoidReader(nn.Module):
    """Wraps `CleanHybridReader` to emit post-sigmoid probabilities."""

    def __init__(self, reader: nn.Module):
        super().__init__()
        self.reader = reader

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.reader(rgb))


def expected_output_shape(role: str, input_shape: tuple[int, int, int, int]) -> tuple[int, ...]:
    batch, _, h, w = input_shape
    if role in ("printed", "hybrid"):
        return (batch, 9, h // 4, w // 4)
    anchors = sum((h // s) * (w // s) for s in (8, 16, 32))
    return (batch, 5 if role == "stage1" else 11, anchors)


def build_export_module(
    role: str,
    *,
    backbone: str = "cspdarknet_s",
    reg_max: int = 16,
    checkpoint: Path | None = None,
) -> nn.Module:
    if role not in MODEL_SPECS:
        raise ValueError(f"Unknown role {role!r}; expected one of {tuple(MODEL_SPECS)}")
    if role in ("printed", "hybrid"):
        reader = CleanHybridReader(backbone=backbone)
        if checkpoint is not None:
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
            sd = ckpt.get("ema") or ckpt.get("state_dict") or ckpt.get("model") or ckpt
            reader.load_state_dict(sd, strict=True)
        return SigmoidReader(reader).eval()

    nc = 1 if role == "stage1" else 7
    sd = None
    use_mnv4 = backbone == "mobilenetv4_conv_medium"
    use_rtmdet = backbone == "clean_rtmdet_s"
    if checkpoint is not None:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        sd = ckpt.get("ema") or ckpt.get("state_dict") or ckpt.get("model") or ckpt
        if isinstance(ckpt, dict) and ckpt.get("arch") == "clean_rtmdet_s":
            use_rtmdet = True
        elif isinstance(sd, dict) and "backbone.stem.0.conv.weight" in sd:
            use_rtmdet = True
        elif isinstance(ckpt, dict) and ckpt.get("arch") == "clean_mnv4":
            use_mnv4 = True
        elif isinstance(sd, dict) and "backbone.encoder.conv_stem.weight" in sd:
            use_mnv4 = True
    if use_rtmdet:
        model: nn.Module = CleanRTMDetS(nc=nc, reg_max=reg_max)
    elif use_mnv4:
        model = CleanMNV4Detector(nc=nc, reg_max=reg_max)
    else:
        model = CleanYOLOX(nc=nc, reg_max=reg_max)
    if sd is not None:
        model.load_state_dict(sd, strict=True)
    model.eval()
    model.export = True
    model.dynamic = role == "stage1"
    return model


def package_size_bytes(mlpackage_dir: Path) -> int:
    return sum(p.stat().st_size for p in mlpackage_dir.rglob("*") if p.is_file())


def export_coreml(
    role: str,
    output: Path,
    *,
    backbone: str = "cspdarknet_s",
    reg_max: int = 16,
    checkpoint: Path | None = None,
    recipe: str = "clean_room_v4",
    license_id: str = "Apache-2.0",
    verify_macos: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Trace and convert a clean-room model to a validated FP16 iOS17 `.mlpackage`."""
    import coremltools as ct

    if output.exists() and not overwrite:
        raise FileExistsError(output)

    spec_cfg = MODEL_SPECS[role]
    shapes: list[tuple[int, int, int, int]] = spec_cfg["shapes"]
    out_name: str = spec_cfg["output_name"]

    digest = (
        hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if checkpoint is not None
        else "untrained-smoke"
    )

    torch.set_num_threads(1)
    model = build_export_module(role, backbone=backbone, reg_max=reg_max, checkpoint=checkpoint)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / output.name
        with torch.inference_mode():
            sample = torch.zeros(shapes[0])
            model(sample)
            traced = torch.jit.trace(model, sample, check_trace=False)
            references: list[tuple[np.ndarray, np.ndarray]] = []
            for shape in shapes:
                rgb = torch.rand(shape, generator=torch.Generator().manual_seed(42))
                expected = model(rgb)
                exp_shape = expected_output_shape(role, shape)
                if tuple(expected.shape) != exp_shape:
                    raise ValueError(
                        f"Unexpected eager {role} output shape {tuple(expected.shape)} != {exp_shape}"
                    )
                traced_out = traced(rgb)
                torch.testing.assert_close(traced_out, expected)
                if verify_macos:
                    references.append((rgb.numpy(), expected.numpy()))

            shape_spec = (
                ct.EnumeratedShapes(shapes=shapes, default=shapes[0])
                if len(shapes) > 1
                else shapes[0]
            )
            converted = ct.convert(
                traced,
                convert_to="mlprogram",
                minimum_deployment_target=ct.target.iOS17,
                inputs=[ct.TensorType(name="rgb", shape=shape_spec, dtype=np.float32)],
                outputs=[ct.TensorType(name=out_name, dtype=np.float32)],
                compute_precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_AND_NE,
                skip_model_load=True,
            )
            det_arch = (
                "clean_rtmdet_s"
                if isinstance(model, CleanRTMDetS)
                else ("clean_mnv4" if isinstance(model, CleanMNV4Detector) else "clean_yolox_s")
            )
            metadata = {
                "debrailler.checkpoint.sha256": digest,
                "debrailler.recipe": recipe,
                "debrailler.license": license_id,
                "debrailler.backbone": backbone if role in ("printed", "hybrid") else det_arch,
                "debrailler.input_hw": ",".join(dict.fromkeys(f"{h}x{w}" for _, _, h, w in shapes)),
            }
            if role == "printed":
                metadata["debrailler.canonical_pitch"] = "16"
                converted.input_description["rgb"] = (
                    "EXIF-oriented canonical RGB, NCHW float32, normalized to [0, 1]."
                )
                converted.output_description[out_name] = (
                    "Stride 4: recto, verso, center, Braille dots 1..6."
                )
            converted.user_defined_metadata.update(metadata)
            converted.save(str(staged))

            spec = ct.utils.load_spec(str(staged))
            (inp,) = spec.description.input
            (out,) = spec.description.output
            constraint = inp.type.multiArrayType
            legal_shapes = [tuple(s.shape) for s in constraint.enumeratedShapes.shapes] or [
                tuple(constraint.shape)
            ]
            fixed_output = tuple(out.type.multiArrayType.shape)
            float32 = ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT32
            if (
                spec.WhichOneof("Type") != "mlProgram"
                or inp.name != "rgb"
                or out.name != out_name
                or constraint.dataType != float32
                or out.type.multiArrayType.dataType != float32
                or any(spec.description.metadata.userDefined.get(k) != v for k, v in metadata.items())
                or legal_shapes != shapes
                or (len(shapes) == 1 and fixed_output != expected_output_shape(role, shapes[0]))
            ):
                raise ValueError(f"Unexpected Core ML {role} tensor contract at {staged}")

            if verify_macos:
                runtime = ct.models.MLModel(str(staged), compute_units=ct.ComputeUnit.CPU_AND_NE)
                for rgb_np, ref_np in references:
                    pred_np = runtime.predict({"rgb": rgb_np})[out_name]
                    if pred_np.shape != ref_np.shape or not np.isfinite(pred_np).all():
                        raise ValueError(f"Invalid Core ML {role} prediction for {rgb_np.shape}")
                    if role in ("printed", "hybrid"):
                        np.testing.assert_allclose(pred_np, ref_np, rtol=0.03, atol=0.025)
                    else:
                        np.testing.assert_allclose(pred_np[:, 4], ref_np[:, 4], rtol=0.03, atol=0.025)

        if output.exists() and overwrite:
            import shutil

            shutil.rmtree(output)
        staged.rename(output)

    size_mib = package_size_bytes(output) / (1024 * 1024)
    return {
        "role": role,
        "backbone": backbone if role in ("printed", "hybrid") else det_arch,
        "output": str(output),
        "shapes": shapes,
        "size_mib": round(size_mib, 2),
        "budget_mib": spec_cfg["size_budget_mib"],
        "within_budget": size_mib <= spec_cfg["size_budget_mib"],
        "params": sum(p.numel() for p in model.parameters()),
    }


def _remove_onnx_source_traces(graph: Any) -> None:
    """Drop PyTorch node diagnostics with source paths. Preserve other metadata and order."""
    for node in graph.node:
        for i in reversed(range(len(node.metadata_props))):
            entry = node.metadata_props[i]
            if entry.key == "pkg.torch.onnx.stack_trace" and re.search(r'File "[^"\n]*[/\\][^"\n]+"', entry.value):
                del node.metadata_props[i]
        for attr in node.attribute:
            if attr.HasField("g"):
                _remove_onnx_source_traces(attr.g)
            for subgraph in attr.graphs:
                _remove_onnx_source_traces(subgraph)


def export_printed_onnx(
    output: Path,
    *,
    backbone: str = "mobilenetv4_conv_medium",
    checkpoint: Path | None = None,
    recipe: str = "clean_room_v4",
    license_id: str = "Apache-2.0",
    opset: int = 18,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Export clean-room `printed` (`CleanHybridReader` + sigmoid) to validated CPU ONNX."""
    import onnx

    if output.exists() and not overwrite:
        raise FileExistsError(output)

    digest = (
        hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if checkpoint is not None
        else "untrained-smoke"
    )
    torch.set_num_threads(1)
    model = build_export_module("printed", backbone=backbone, checkpoint=checkpoint)
    sample = torch.zeros(1, 3, 1024, 1024)
    output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        prog = torch.onnx.export(
            model,
            (sample,),
            dynamo=True,
            opset_version=opset,
            input_names=["rgb"],
            output_names=["probabilities"],
        )
        assert prog is not None
        graph = prog.model_proto

    # Strip machine-specific traceback paths before writing any model bytes.
    _remove_onnx_source_traces(graph.graph)
    for function in graph.functions:
        _remove_onnx_source_traces(function)
    meta = {
        "input_multiple": "32",
        "debrailler.checkpoint.sha256": digest,
        "debrailler.recipe": recipe,
        "debrailler.license": license_id,
        "debrailler.backbone": backbone,
        "debrailler.canonical_pitch": "16",
    }
    existing = {p.key: p for p in graph.metadata_props}
    for k, v in meta.items():
        if k in existing:
            existing[k].value = v
        else:
            p = graph.metadata_props.add()
            p.key = k
            p.value = v
    onnx.checker.check_model(graph)
    onnx.save(graph, str(output))
    size_mib = output.stat().st_size / (1024 * 1024)
    return {
        "role": "printed_onnx",
        "backbone": backbone,
        "output": str(output),
        "shape": [1, 3, 1024, 1024],
        "size_mib": round(size_mib, 2),
        "file_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "checkpoint_sha256": digest,
        "opset": opset,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=(*MODEL_SPECS, "printed_onnx"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--backbone", choices=(*SUPPORTED_BACKBONES, "clean_rtmdet_s"), default="cspdarknet_s")
    cli.add_argument("--reg-max", type=int, default=16)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--recipe", default="clean_room_v4")
    cli.add_argument("--license", default="Apache-2.0")
    cli.add_argument("--verify-macos", action="store_true")
    cli.add_argument("--overwrite", action="store_true")
    args = cli.parse_args()
    if args.role == "printed_onnx":
        info = export_printed_onnx(
            args.output,
            backbone=args.backbone,
            checkpoint=args.checkpoint,
            recipe=args.recipe,
            license_id=args.license,
            overwrite=args.overwrite,
        )
    else:
        info = export_coreml(
            args.role,
            args.output,
            backbone=args.backbone,
            reg_max=args.reg_max,
            checkpoint=args.checkpoint,
            recipe=args.recipe,
            license_id=args.license,
            verify_macos=args.verify_macos,
            overwrite=args.overwrite,
        )
    print(info, flush=True)


if __name__ == "__main__":
    main()
