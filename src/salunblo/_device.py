"""Select an available inference and calibration device before loading weights."""

import torch


def resolve_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    device = torch.device(requested)
    if device.type not in ("cpu", "cuda", "mps"):
        raise ValueError("Supported devices are auto, cpu, cuda, cuda:0, ..., mps")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Select device='cpu' or install CUDA-enabled PyTorch on an NVIDIA machine."
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {device.index} is unavailable.")
    if device.type == "mps":
        if device.index not in (None, 0):
            raise ValueError("MPS supports only a single device: mps or mps:0")
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "MPS is unavailable. Use a Mac with an MPS-capable GPU and an "
                "MPS-enabled PyTorch installation, or select device='cpu'."
            )
    return device
