"""DL-YOLO weight converter.

Takes the path to *any* Ultralytics-loadable YOLO detection checkpoint
(``.pt``) - any version/scale ultralytics itself can unpickle (YOLOv5/v8/v9/
v10/v11/v12/..., any nc, any input channel count) - and produces a new
``.pt`` holding a DL-YOLO detection model (`dlyolo/cfg/dlyolo11.yaml`) of a
matching scale and class count.

Because the converter only ever matches source and target tensors by
(parameter name, shape) - via Ultralytics' own `intersect_dicts`, the exact
mechanism `BaseModel.load()` uses for ordinary transfer learning - it needs
no per-architecture special-casing: every layer the paper's MSF-Conv /
C3k2-DWR modules did *not* touch (backbone C3k2 blocks, SPPF, C2PSA, the
neck's own stride-2 convs, and the Detect head when nc matches) carries its
weights over verbatim from any source sharing that sub-structure; every
layer they replaced is freshly initialized. This is a conservative,
auditable strategy on purpose: it never guesses that two same-shaped but
semantically unrelated tensors should be swapped in for each other.

The output is a standard Ultralytics checkpoint dict (`{"model": ..., ...}`)
loadable with `ultralytics.YOLO(path)` / trainable with `.train()` exactly
like any other `.pt` - the one extra requirement is `import dlyolo` before
loading it, so the custom module classes referenced by the pickled model are
importable (see dl-yolo/README.md).
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
from ultralytics import __version__ as ULTRALYTICS_VERSION
from ultralytics.nn.tasks import DetectionModel, guess_model_scale, load_checkpoint
from ultralytics.utils import DEFAULT_CFG_DICT, YAML
from ultralytics.utils.torch_utils import intersect_dicts

from .registry import register

DLYOLO_CFG = Path(__file__).parent / "cfg" / "dlyolo11.yaml"
SCALES = ("n", "s", "m", "l", "x")


def convert(
    source: str | Path,
    out: str | Path,
    scale: str | None = None,
    nc: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Convert a source YOLO checkpoint's weights into a DL-YOLO checkpoint.

    Args:
        source: Path to the source ``.pt`` (any Ultralytics-loadable YOLO detection checkpoint).
        out: Output ``.pt`` path.
        scale: DL-YOLO scale to build (one of "n"/"s"/"m"/"l"/"x"). Defaults to the
            source checkpoint's own scale if it can be determined, else "s" (the
            scale the DL-YOLO paper reports results at).
        nc: Number of classes for the output model. Defaults to the source's nc.
        verbose: Print a per-layer transfer report.

    Returns:
        A report dict with transfer statistics (also embedded in the saved checkpoint
        under the "dlyolo_report" key).
    """
    register()
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(source)

    src_model, src_ckpt = load_checkpoint(str(source), device="cpu")
    src_model = src_model.float().eval()
    src_yaml = src_model.yaml or {}
    target_scale = scale or src_yaml.get("scale") or guess_model_scale(source) or "s"
    if target_scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}, got {target_scale!r}")
    target_nc = nc if nc is not None else src_yaml.get("nc", 80)
    ch = src_yaml.get("channels", 3)

    dst_yaml = YAML.load(DLYOLO_CFG)
    dst_yaml["scale"] = target_scale
    dst_yaml["nc"] = target_nc
    dst_model = DetectionModel(deepcopy(dst_yaml), ch=ch, nc=target_nc, verbose=False)
    dst_model.eval()

    src_sd = src_model.state_dict()
    dst_sd = dst_model.state_dict()
    transferred = intersect_dicts(src_sd, dst_sd)
    transferred = _drop_shape_coincidences(dst_model, transferred)
    dst_model.load_state_dict(transferred, strict=False)

    report = _build_report(dst_model, dst_sd, transferred, source, target_scale, target_nc)
    if verbose:
        _print_report(report)

    ckpt = {
        "model": dst_model,
        "train_args": {**DEFAULT_CFG_DICT, **src_ckpt.get("train_args", {}), "model": str(DLYOLO_CFG)},
        "epoch": -1,
        "best_fitness": None,
        "optimizer": None,
        "date": None,
        "version": ULTRALYTICS_VERSION,
        "dlyolo_source_checkpoint": str(source),
        "dlyolo_report": report,
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out)
    if verbose:
        print(f"\nSaved DL-YOLO checkpoint to {out}")
    return report


def _drop_shape_coincidences(
    dst_model: DetectionModel, transferred: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Drop `intersect_dicts` matches that are shape coincidences rather than a real
    correspondence between source and target computation.

    `C3k2DWR.cv1`/`cv2` perform the exact same operation as stock `C3k2.cv1`/`cv2`
    (same input, same role in the graph - only the bottleneck stack between them
    changes), so transferring their weights *and* BatchNorm running stats is a
    correct, deliberate choice. `C3k2DWR.m` (its internal `BottleneckDWR`/`C3kDWR`
    stack), by contrast, is architecturally different from stock C3k2's `Bottleneck`/
    `C3k` stack - any name+shape match found there (e.g. two unrelated
    `BatchNorm2d` layers that happen to normalize the same channel count) is
    incidental, not a real correspondence, and must not be transferred.
    """
    from .modules import C3k2DWR

    filtered = {}
    for k, v in transferred.items():
        layer_idx = int(k.split(".")[1])
        m = dst_model.model[layer_idx]
        if isinstance(m, C3k2DWR) and ".m." in k:
            continue
        filtered[k] = v
    return filtered


def _build_report(
    dst_model: DetectionModel,
    dst_sd: dict[str, torch.Tensor],
    transferred: dict[str, torch.Tensor],
    source: Path,
    scale: str,
    nc: int,
) -> dict[str, Any]:
    total_params = sum(v.numel() for v in dst_sd.values())
    transferred_params = sum(v.numel() for v in transferred.values())

    per_layer = []
    for i, m in enumerate(dst_model.model):
        prefix = f"model.{i}."
        keys = [k for k in dst_sd if k.startswith(prefix)]
        matched = [k for k in keys if k in transferred]
        per_layer.append(
            {
                "index": i,
                "type": getattr(m, "type", type(m).__name__),
                "tensors": len(keys),
                "tensors_transferred": len(matched),
                "fully_transferred": bool(keys) and len(matched) == len(keys),
            }
        )

    return {
        "source": str(source),
        "scale": scale,
        "nc": nc,
        "tensors_total": len(dst_sd),
        "tensors_transferred": len(transferred),
        "params_total": total_params,
        "params_transferred": transferred_params,
        "params_transferred_pct": round(100 * transferred_params / max(total_params, 1), 2),
        "per_layer": per_layer,
    }


def _print_report(report: dict[str, Any]) -> None:
    print(f"DL-YOLO conversion: {report['source']} -> dlyolo11{report['scale']} (nc={report['nc']})")
    print(f"  tensors transferred: {report['tensors_transferred']}/{report['tensors_total']}")
    print(
        f"  params transferred:  {report['params_transferred']:,}/{report['params_total']:,} "
        f"({report['params_transferred_pct']}%)"
    )
    print(f"  {'idx':>3} {'type':<20} {'status':>10}  tensors")
    for layer in report["per_layer"]:
        if not layer["tensors"]:
            continue
        status = "yes" if layer["fully_transferred"] else ("partial" if layer["tensors_transferred"] else "new")
        print(
            f"  {layer['index']:>3} {layer['type']:<20} {status:>10}  "
            f"({layer['tensors_transferred']}/{layer['tensors']})"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Convert a YOLO .pt checkpoint into a DL-YOLO .pt checkpoint.")
    p.add_argument("source", help="path to the source YOLO .pt weights")
    p.add_argument("out", help="output DL-YOLO .pt path")
    p.add_argument("--scale", choices=list(SCALES), default=None, help="DL-YOLO scale (default: inferred from source)")
    p.add_argument("--nc", type=int, default=None, help="number of classes (default: source's nc)")
    p.add_argument("-q", "--quiet", action="store_true", help="suppress the transfer report")
    args = p.parse_args()
    convert(args.source, args.out, scale=args.scale, nc=args.nc, verbose=not args.quiet)


if __name__ == "__main__":
    main()
