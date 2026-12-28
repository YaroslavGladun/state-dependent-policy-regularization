import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: needs the CUDA simulator / renderer")


def pytest_collection_modifyitems(config, items):
    import torch
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="no CUDA device")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
