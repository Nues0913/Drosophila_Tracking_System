"""Make a self-contained deployment bundle and verify it can be reloaded."""

import argparse
import json
from pathlib import Path

from flytrack_v3.deployment import export_bundle, load_bundle

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("artifact", "head", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    card = export_bundle(args.artifact, args.head, args.out)
    load_bundle(args.out)
    print(json.dumps(card))
