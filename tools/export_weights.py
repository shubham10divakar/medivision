"""Converts the training checkpoints to weights/<model>.safetensors with the names of medivision.nets. Not in the package.

    python tools/export_weights.py [output folder]

The places of the checkpoints are in tools/sources.json, which stays on the training computer. Existing files are skipped.
"""
import json
import re
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from medivision.nets import build
from medivision.predictor import REGISTRY

torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])         # a version string in one checkpoint

RENAME = {
    "mlp": [(r"^head\.", "fc.")],
    "xray": [(r"^module\.", ""), (r"^classifier\.", "fc.")],
    "xray_densenet": [(r"^module\.(backbone\.)?", "net.")],
    "timm": [(r"^(?!head\.)", "backbone."), (r"^head\.fc\.", "fc.")],
    "net": [(r"^", "net.")],
    "same": [],
    "senet": [(r"\.se\.excitation\.", ".se."), (r"^head\.", "fc.")],
    "backbone": [(r"^backbone\.", ""), (r"^classifier\.", "fc.")],
    "custom_resnet": [(r"^stem\.0\.", "conv1."), (r"^stem\.1\.", "bn1."), (r"^head\.", "fc."), (r"^s(\d)_down\.", r"layer\1.0."),
             (r"^s(\d)\.blocks\.(\d+)\.", lambda m: f"layer{m[1]}.{int(m[2]) + 1}."), (r"\.short\.conv\.", ".downsample.0."),
             (r"\.short\.bn\.norms\.0\.", ".downsample.1."), (r"\.c(\d)\.", r".conv\1."), (r"\.n(\d)\.norms\.0\.", r".bn\1.")],
}


def main(out):
    out.mkdir(exist_ok=True)
    for name, src in json.loads((Path(__file__).parent / "sources.json").read_text(encoding="utf-8"))["weights"].items():
        if (out / f"{name}.safetensors").exists():
            continue
        state = torch.load(src["file"], map_location="cpu", weights_only=True)
        state = state[src["key"]] if src["key"] else state
        renamed = {}
        for k, v in state.items():
            for a, b in RENAME[src["names"]]:
                k = re.sub(a, b, k)
            renamed[k] = v.contiguous().clone()
        assert len(renamed) == len(state)
        m = REGISTRY["models"][name]
        build(m["architecture"], len(REGISTRY["datasets"][m["dataset"]]["classes"])).load_state_dict(renamed)      # strict
        save_file(renamed, out / m["file"], metadata={"format": "pt", "model": name})
        print(f"{name:28} {(out / m['file']).stat().st_size / 1e6:6.1f} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "weights")
