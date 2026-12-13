"""Read the withdrawn R1 design as fixture data, without an execution protocol."""

import yaml
from flytrack_v3.train import sha256

from scripts.v3.evaluate import CONFIG, ROOT


def r1_record():
    cfg = yaml.safe_load(CONFIG.read_text())
    assert cfg["status"] == "withdrawn"
    assert sha256(ROOT / cfg["parent"]) == cfg["parent_sha256"]
    return cfg
