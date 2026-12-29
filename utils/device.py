"""Device selection for single-process commands and local examples."""

import torch


def resolve_device(requested: str | None = "auto") -> str:
    """Allow an explicit PyTorch device or select the available accelerator."""
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
