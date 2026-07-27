"""Runtime registration of DL-YOLO's custom modules into Ultralytics.

Ultralytics' YAML model parser (`ultralytics.nn.tasks.parse_model`) decides
how to auto-scale each module's constructor args (by the yaml's width/depth
multipliers) by checking membership in two *local* `frozenset`s
(`base_modules`, `repeat_modules`) that are rebuilt from hard-coded names on
every call. There is no public hook to extend those sets, and the framework
must not be edited on disk (the site-packages copy of ultralytics stays
untouched) - so the only way to teach `parse_model` about `MSFConv` /
`C3k2DWR` is to replace `ultralytics.nn.tasks.parse_model` at runtime with an
equivalent function that also recognizes them.

`register()` does exactly that. The replacement below is a line-for-line
copy of `parse_model` from the ultralytics version pinned in this repo's
target venv (8.4.55), with exactly two additions marked "# DL-YOLO:" and
nothing else changed, so parsing of every module ultralytics already knows
about is byte-for-byte identical to stock (verified in
tests/test_convert.py::test_patched_parse_model_matches_stock).

Call `register()` (or simply `import dlyolo`, which calls it on import)
once, before building/loading any DL-YOLO model.
"""

from __future__ import annotations

import ast
import contextlib

import torch

import ultralytics.nn.tasks as tasks
from ultralytics.utils import LOGGER, colorstr
from ultralytics.utils.ops import make_divisible

from .modules import C3k2DWR, MSFConv

_NAMES_FROM_TASKS = (
    "Classify Conv ConvTranspose GhostConv Bottleneck GhostBottleneck SPP SPPF "
    "C2fPSA C2PSA DWConv Focus BottleneckCSP C1 C2 C2f C3k2 RepNCSPELAN4 ELAN1 "
    "ADown AConv SPPELAN C2fAttn C3 C3TR C3Ghost DWConvTranspose2d C3x RepC3 PSA "
    "SCDown C2fCIB A2C2f AIFI HGStem HGBlock ResNetLayer Concat Detect WorldDetect "
    "YOLOEDetect Segment Segment26 YOLOESegment YOLOESegment26 Pose Pose26 OBB OBB26 "
    "SemanticSegment v10Detect ImagePoolingAttn RTDETRDecoder CBLinear CBFuse "
    "TorchVision Index"
).split()
for _name in _NAMES_FROM_TASKS:
    globals()[_name] = getattr(tasks, _name)
del _name

_REGISTERED = False


def _dlyolo_parse_model(d, ch, verbose=True):
    """Parse a YOLO model.yaml dict into a PyTorch model (DL-YOLO-aware copy of
    `ultralytics.nn.tasks.parse_model`, ultralytics==8.4.55)."""
    legacy = True
    max_channels = float("inf")
    nc, act, scales, end2end = (d.get(x) for x in ("nc", "activation", "scales", "end2end"))
    reg_max = d.get("reg_max", 16)
    depth, width, kpt_shape = (d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape"))
    scale = d.get("scale")
    if scales:
        if not scale:
            scale = next(iter(scales.keys()))
            LOGGER.warning(f"no model scale passed. Assuming scale='{scale}'.")
        depth, width, max_channels = scales[scale]

    if act:
        Conv.default_act = eval(act)
        if verbose:
            LOGGER.info(f"{colorstr('activation:')} {act}")

    if verbose:
        LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")
    ch = [ch]
    layers, save, c2 = [], [], ch[-1]
    base_modules = frozenset(
        {
            Classify, Conv, ConvTranspose, GhostConv, Bottleneck, GhostBottleneck, SPP, SPPF,
            C2fPSA, C2PSA, DWConv, Focus, BottleneckCSP, C1, C2, C2f, C3k2, RepNCSPELAN4, ELAN1,
            ADown, AConv, SPPELAN, C2fAttn, C3, C3TR, C3Ghost, torch.nn.ConvTranspose2d,
            DWConvTranspose2d, C3x, RepC3, PSA, SCDown, C2fCIB, A2C2f,
            MSFConv,  # DL-YOLO: same arg convention as Conv (c1, c2, *rest)
            C3k2DWR,  # DL-YOLO: same arg convention as C3k2
        }
    )
    repeat_modules = frozenset(
        {
            BottleneckCSP, C1, C2, C2f, C3k2, C2fAttn, C3, C3TR, C3Ghost, C3x, RepC3,
            C2fPSA, C2fCIB, C2PSA, A2C2f,
            C3k2DWR,  # DL-YOLO: repeated `n` times like C3k2
        }
    )
    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):
        m = (
            getattr(torch.nn, m[3:])
            if "nn." in m
            else getattr(__import__("torchvision").ops, m[16:])
            if "torchvision.ops." in m
            else globals()[m]
        )
        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError):
                    args[j] = locals()[a] if a in locals() else ast.literal_eval(a)
        n = n_ = max(round(n * depth), 1) if n > 1 else n
        if m in base_modules:
            c1, c2 = ch[f], args[0]
            if c2 != nc:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            if m is C2fAttn:
                args[1] = make_divisible(min(args[1], max_channels // 2) * width, 8)
                args[2] = int(max(round(min(args[2], max_channels // 2 // 32)) * width, 1) if args[2] > 1 else args[2])

            args = [c1, c2, *args[1:]]
            if m in repeat_modules:
                args.insert(2, n)
                n = 1
            if m is C3k2:
                legacy = False
                if scale in "mlx":
                    args[3] = True
            if m is C3k2DWR:  # DL-YOLO: mirror C3k2's m/l/x -> c3k=True convention
                legacy = False
                if scale in "mlx":
                    args[3] = True
            if m is A2C2f:
                legacy = False
                if scale in "lx":
                    args.extend((True, 1.2))
            if m is C2fCIB:
                legacy = False
        elif m is AIFI:
            args = [ch[f], *args]
        elif m in frozenset({HGStem, HGBlock}):
            c1, cm, c2 = ch[f], args[0], args[1]
            args = [c1, cm, c2, *args[2:]]
            if m is HGBlock:
                args.insert(4, n)
                n = 1
        elif m is ResNetLayer:
            c2 = args[1] if args[3] else args[1] * 4
        elif m is torch.nn.BatchNorm2d:
            args = [ch[f]]
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        elif m in frozenset(
            {
                Detect, WorldDetect, YOLOEDetect, Segment, Segment26, YOLOESegment, YOLOESegment26,
                Pose, Pose26, OBB, OBB26,
            }
        ):
            args.extend([reg_max, end2end, [ch[x] for x in f]])
            if m is Segment or m is YOLOESegment or m is Segment26 or m is YOLOESegment26:
                args[2] = make_divisible(min(args[2], max_channels) * width, 8)
            if m in {Detect, YOLOEDetect, Segment, Segment26, YOLOESegment, YOLOESegment26, Pose, Pose26, OBB, OBB26}:
                m.legacy = legacy
        elif m is SemanticSegment:
            args.append([ch[x] for x in f])
        elif m is v10Detect:
            args.append([ch[x] for x in f])
        elif m is ImagePoolingAttn:
            args.insert(1, [ch[x] for x in f])
        elif m is RTDETRDecoder:
            args.insert(1, [ch[x] for x in f])
        elif m is CBLinear:
            c2 = args[0]
            c1 = ch[f]
            args = [c1, c2, *args[1:]]
        elif m is CBFuse:
            c2 = ch[f[-1]]
        elif m in frozenset({TorchVision, Index}):
            c2 = args[0]
            c1 = ch[f]
            args = [*args[1:]]
        else:
            c2 = ch[f]

        m_ = torch.nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
        t = str(m)[8:-2].replace("__main__.", "")
        m_.np = sum(x.numel() for x in m_.parameters())
        m_.i, m_.f, m_.type = i, f, t
        if verbose:
            LOGGER.info(f"{i:>3}{f!s:>20}{n_:>3}{m_.np:10.0f}  {t:<45}{args!s:<30}")
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    return torch.nn.Sequential(*layers), sorted(save)


def register() -> None:
    """Monkeypatch `ultralytics.nn.tasks.parse_model` so it recognizes DL-YOLO's
    custom modules. Idempotent - safe to call multiple times."""
    global _REGISTERED
    tasks.parse_model = _dlyolo_parse_model
    # Also expose the custom classes on the tasks module so that any other
    # ultralytics code path resolving module names via `tasks.<Name>` (e.g.
    # future ultralytics versions, or `eval()`-based yaml args) finds them.
    tasks.MSFConv = MSFConv
    tasks.C3k2DWR = C3k2DWR
    _REGISTERED = True


def is_registered() -> bool:
    return _REGISTERED
