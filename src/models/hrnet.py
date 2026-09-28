from __future__ import annotations

import importlib.util
import sys
import threading
import types
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


HRNETV2_W32_CHECKPOINT = "open-mmlab://msra/hrnetv2_w32"
HRNETV2_W32_CHANNELS = (32, 64, 128, 256)
HRNETV2_W40_CHECKPOINT = "open-mmlab://msra/hrnetv2_w40"
HRNETV2_W40_CHANNELS = (40, 80, 160, 320)
_MMSEG_RUNTIME_PREFIX = "_fungseg_mmseg_runtime"
_MMSEG_LOAD_LOCK = threading.Lock()


def _make_package(name: str, path: Path) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__package__ = name
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load MMSegmentation module from {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_mmseg_hrnet_classes() -> tuple[type[nn.Module], type[nn.Module]]:
    """Load only MMSeg modules needed by plain HRNet, avoiding optional ops.

    MMSegmentation 1.2 eagerly imports every model when ``mmseg.models`` is
    imported. Some unrelated models import compiled ``mmcv.ops`` extensions.
    The plain HRNet/FCN path needs only mmcv-lite's Python CNN builders, so the
    upstream source modules are loaded under a private package namespace.
    """
    hrnet_name = f"{_MMSEG_RUNTIME_PREFIX}.models.backbones.hrnet"
    fcn_name = f"{_MMSEG_RUNTIME_PREFIX}.models.decode_heads.fcn_head"
    with _MMSEG_LOAD_LOCK:
        if hrnet_name in sys.modules and fcn_name in sys.modules:
            return sys.modules[hrnet_name].HRNet, sys.modules[fcn_name].FCNHead

        try:
            import mmseg
            from mmseg.registry import MODELS  # noqa: F401
        except ImportError as error:
            raise ImportError(
                "HRNetV2 requires mmsegmentation, mmengine, and "
                "mmcv-lite. Install the project requirements with "
                "'pip install -r requirements.txt'."
            ) from error

        models_path = Path(mmseg.__file__).resolve().parent / "models"
        required = (
            models_path / "backbones/hrnet.py",
            models_path / "decode_heads/fcn_head.py",
        )
        if not all(path.is_file() for path in required):
            raise ImportError(
                "The installed MMSegmentation package does not contain the "
                "expected HRNet and FCNHead modules."
            )

        prefix = _MMSEG_RUNTIME_PREFIX
        _make_package(prefix, models_path.parent)
        _make_package(f"{prefix}.models", models_path)
        utils_package = _make_package(f"{prefix}.models.utils", models_path / "utils")
        _make_package(f"{prefix}.models.backbones", models_path / "backbones")

        wrappers = _load_module(
            f"{prefix}.models.utils.wrappers", models_path / "utils/wrappers.py"
        )
        res_layer = _load_module(
            f"{prefix}.models.utils.res_layer", models_path / "utils/res_layer.py"
        )
        utils_package.resize = wrappers.resize
        utils_package.Upsample = wrappers.Upsample
        utils_package.ResLayer = res_layer.ResLayer

        _load_module(
            f"{prefix}.models.backbones.resnet", models_path / "backbones/resnet.py"
        )
        hrnet_module = _load_module(hrnet_name, models_path / "backbones/hrnet.py")

        _make_package(f"{prefix}.models.decode_heads", models_path / "decode_heads")
        losses_package = _make_package(f"{prefix}.models.losses", models_path / "losses")
        _load_module(
            f"{prefix}.models.losses.utils", models_path / "losses/utils.py"
        )
        accuracy_module = _load_module(
            f"{prefix}.models.losses.accuracy", models_path / "losses/accuracy.py"
        )
        cross_entropy_module = _load_module(
            f"{prefix}.models.losses.cross_entropy_loss",
            models_path / "losses/cross_entropy_loss.py",
        )
        losses_package.accuracy = accuracy_module.accuracy
        builder_module = types.ModuleType(f"{prefix}.models.builder")

        def build_loss(config: dict[str, Any]) -> nn.Module:
            config = dict(config)
            loss_type = config.pop("type")
            if loss_type != "CrossEntropyLoss":
                raise ValueError(f"Unsupported internal FCNHead loss: {loss_type}")
            return cross_entropy_module.CrossEntropyLoss(**config)

        builder_module.build_loss = build_loss
        sys.modules[builder_module.__name__] = builder_module

        # BaseDecodeHead uses these only for type aliases and its optional
        # pixel sampler. fungseg supplies its own loss and does not use a
        # decode-head sampler, so importing their eager package initializers
        # would only pull in unrelated compiled MMCV operators.
        missing = object()
        previous_modules: dict[str, object] = {}
        lightweight_utils = types.ModuleType("mmseg.utils")
        lightweight_utils.ConfigType = dict
        lightweight_utils.SampleList = list
        lightweight_structures = types.ModuleType("mmseg.structures")
        lightweight_structures.build_pixel_sampler = lambda *args, **kwargs: None
        for name, module in (
            ("mmseg.utils", lightweight_utils),
            ("mmseg.structures", lightweight_structures),
        ):
            previous_modules[name] = sys.modules.get(name, missing)
            sys.modules[name] = module
        try:
            _load_module(
                f"{prefix}.models.decode_heads.decode_head",
                models_path / "decode_heads/decode_head.py",
            )
            fcn_module = _load_module(fcn_name, models_path / "decode_heads/fcn_head.py")
        finally:
            for name, previous in previous_modules.items():
                if previous is missing:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous

        return hrnet_module.HRNet, fcn_module.FCNHead


def _hrnetv2_extra(channels: tuple[int, ...]) -> dict[str, dict[str, Any]]:
    return {
        "stage1": {
            "num_modules": 1,
            "num_branches": 1,
            "block": "BOTTLENECK",
            "num_blocks": (4,),
            "num_channels": (64,),
        },
        "stage2": {
            "num_modules": 1,
            "num_branches": 2,
            "block": "BASIC",
            "num_blocks": (4, 4),
            "num_channels": channels[:2],
        },
        "stage3": {
            "num_modules": 4,
            "num_branches": 3,
            "block": "BASIC",
            "num_blocks": (4, 4, 4),
            "num_channels": channels[:3],
        },
        "stage4": {
            "num_modules": 3,
            "num_branches": 4,
            "block": "BASIC",
            "num_blocks": (4, 4, 4, 4),
            "num_channels": channels,
        },
    }


class MMSegHRNetV2W32(nn.Module):
    """MMSegmentation HRNetV2-W32 with its standard resize-concat FCN head."""

    channels = HRNETV2_W32_CHANNELS
    checkpoint = HRNETV2_W32_CHECKPOINT

    def __init__(
        self,
        *,
        in_channels: int = 3,
        num_classes: int = 3,
        encoder_weights: str | None = "imagenet",
    ) -> None:
        super().__init__()
        HRNet, FCNHead = _load_mmseg_hrnet_classes()

        if encoder_weights not in {None, "imagenet"}:
            raise ValueError(
                "HRNetV2 encoder_weights must be 'imagenet' or null."
            )

        norm_cfg = {"type": "SyncBN", "requires_grad": True}
        init_cfg = (
            {"type": "Pretrained", "checkpoint": self.checkpoint}
            if encoder_weights == "imagenet"
            else None
        )
        self.encoder = HRNet(
            extra=_hrnetv2_extra(self.channels),
            in_channels=int(in_channels),
            norm_cfg=norm_cfg,
            norm_eval=False,
            init_cfg=init_cfg,
        )
        self.decoder = FCNHead(
            in_channels=list(self.channels),
            in_index=(0, 1, 2, 3),
            channels=sum(self.channels),
            input_transform="resize_concat",
            kernel_size=1,
            num_convs=1,
            concat_input=False,
            dropout_ratio=-1,
            num_classes=int(num_classes),
            norm_cfg=norm_cfg,
            align_corners=False,
            loss_decode={
                "type": "CrossEntropyLoss",
                "use_sigmoid": False,
                "loss_weight": 1.0,
            },
        )
        self.encoder.init_weights()
        self.decoder.init_weights()

    @property
    def segmentation_head(self) -> nn.Module:
        """Expose the classifier without registering a second checkpoint path."""
        return self.decoder.conv_seg

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        input_size = inputs.shape[-2:]
        logits = self.decoder(self.encoder(inputs))
        return F.interpolate(
            logits,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )


class MMSegHRNetV2W40(MMSegHRNetV2W32):
    """HRNetV2-W40 with a 600-channel resize-concat FCN head."""

    channels = HRNETV2_W40_CHANNELS
    checkpoint = HRNETV2_W40_CHECKPOINT


class MMSegHRNetV2W18(MMSegHRNetV2W32):
    """HRNetV2-W18 using the same MMSeg backbone and ImageNet pipeline."""

    channels = (18, 36, 72, 144)
    checkpoint = "open-mmlab://msra/hrnetv2_w18"


class MMSegHRNetV2W48(MMSegHRNetV2W32):
    """HRNetV2-W48 using the same MMSeg backbone and ImageNet pipeline."""

    channels = (48, 96, 192, 384)
    checkpoint = "open-mmlab://msra/hrnetv2_w48"
