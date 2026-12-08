"""Device resolution shared by the PyTorch encoders."""

import torch


def resolve_device(device: str) -> str:
    """Resolve ``"auto"`` to ``cuda`` when a GPU is available, else ``cpu``; return any other value as is."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device
