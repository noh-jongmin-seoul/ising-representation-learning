import torch


def resolve_device(request: str = "auto") -> torch.device:
    """Prefer MPS in auto mode. Honor an explicit backend or fail visibly."""
    if request == "auto":
        request = "mps" if torch.backends.mps.is_available() else "cpu"
    if request not in ("cpu", "mps"):
        raise ValueError(f"Unknown device: {request}")
    if request == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    return torch.device(request)
