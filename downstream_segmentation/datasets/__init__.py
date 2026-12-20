"""Register dataset adapters here. F01 predates the dataset configuration key."""
from .funet.data import Funet
from .peld.data import Peld

ADAPTERS = {"funet": Funet, "peld": Peld}


def build(cfg, split):
    return ADAPTERS[cfg.get("dataset", "funet")](cfg["data"], split, cfg["size"])
