"""Atomic checkpoint replacement: readers never observe a partially written ZIP."""
import os
from pathlib import Path
import uuid
import functools
import inspect

import torch

_PROVENANCE={}


def register_provenance(value):
    global _PROVENANCE
    _PROVENANCE=dict(value)


def fixed_evaluation_noise(fn):
    """Repeat validation sensor noise without perturbing the training RNG stream."""
    signature=inspect.signature(fn)
    @functools.wraps(fn)
    def wrapped(*args,**kwargs):
        bound=signature.bind(*args,**kwargs);bound.apply_defaults()
        with torch.random.fork_rng():
            torch.manual_seed(int(bound.arguments['seed'])+1_000_000)
            return fn(*args,**kwargs)
    return wrapped


def atomic_save(value,path):
    if isinstance(value,dict) and _PROVENANCE:
        value=dict(value,checkpoint_schema=1,provenance=_PROVENANCE)
    path=Path(path)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        torch.save(value,temporary)
        os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)
