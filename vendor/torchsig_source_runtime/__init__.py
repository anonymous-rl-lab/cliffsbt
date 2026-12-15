"""Install the experiment-only signal namespace without replacing real PyTorch."""
from __future__ import annotations
import sys


def install_runtime() -> None:
    """Install once on explicit request; refuse to overwrite external TorchSig."""
    present = sys.modules.get("torchsig")
    if present is not None:
        if getattr(present, "__cliff_numpy_runtime__", False):
            return
        raise RuntimeError("An external torchsig module is already loaded. Run Cliff signal experiments in a fresh process.")
    from . import torchsig_official_source_numpy_runtime as runtime
    sentinel = object()
    real_torch = sys.modules.get("torch", sentinel)
    try:
        runtime.install()
        sys.modules["torchsig"].__cliff_numpy_runtime__ = True
    finally:
        if real_torch is sentinel:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = real_torch
