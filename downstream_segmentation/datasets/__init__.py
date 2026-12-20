"""Register dataset adapters here. F01 predates the dataset configuration key."""
from .funet.data import Funet

ADAPTERS = {"funet": Funet}


def build(cfg, split):
    return ADAPTERS[cfg.get("dataset", "funet")](cfg["data"], split, cfg["size"])
