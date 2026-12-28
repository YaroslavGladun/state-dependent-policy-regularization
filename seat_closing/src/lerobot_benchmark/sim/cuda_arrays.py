"""SAPIEN's CUDA arrays as torch tensors without the host-memory leak of PyTorch's `__cuda_array_interface__` route.

`CudaArray.torch()` hands the array to `torch.as_tensor`, which reads `__cuda_array_interface__`; PyTorch 2.11 never
releases what it read there (about 270 bytes of host memory per call). ManiSkill calls `.torch()` for every read and
write of the simulation state, a few times per env step: a 512-env PPO run grew by about 28 MB per iteration and the
kernel killed it after 7.5 hours with 67 GB in use. DLPack gives the same zero-copy view and leaves nothing behind.
"""
from __future__ import annotations

import torch


def as_torch(array) -> torch.Tensor:
    """The array's memory as a torch tensor: shared, not copied, so a write reaches the simulator."""
    return torch.from_dlpack(array.dlpack())


def install() -> None:
    """Make every `CudaArray.torch()` of this process go through DLPack. Calling it again changes nothing."""
    from sapien.pysapien import CudaArray

    if CudaArray.torch is not as_torch:
        CudaArray.torch = as_torch
