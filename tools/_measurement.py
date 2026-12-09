"""Synchronized wall time and process/device memory for real-model checks."""

import platform
import threading
import time
from importlib.metadata import version

import psutil
import torch


def synchronize(device):
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def environment(device, threads):
    device = torch.device(device)
    return dict(
        platform=platform.platform(),
        python=platform.python_version(),
        processor=platform.processor(),
        logical_cpus=psutil.cpu_count(),
        physical_ram_bytes=psutil.virtual_memory().total,
        torch=torch.__version__,
        torchvision=version("torchvision"),
        numpy=version("numpy"),
        salunblo=version("salunblo"),
        device=str(device),
        device_name=(
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.processor()
        ),
        cuda=torch.version.cuda,
        threads=threads,
    )


def measure(function, device):
    """RSS is sampled every 10 ms; CUDA peaks cover this process's allocator."""
    device = torch.device(device)
    process = psutil.Process()
    synchronize(device)
    baseline = process.memory_info().rss
    peak = [baseline]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.01):
            peak[0] = max(peak[0], process.memory_info().rss)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    start = time.perf_counter()
    try:
        value = function()
        synchronize(device)
        seconds = time.perf_counter() - start
    finally:
        stop.set()
        worker.join()
    peak[0] = max(peak[0], process.memory_info().rss)
    return value, dict(
        seconds=seconds,
        rss_baseline_bytes=baseline,
        rss_peak_bytes=peak[0],
        cuda_peak_allocated_bytes=(
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        cuda_peak_reserved_bytes=(
            torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
        ),
    )
