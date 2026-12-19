import json
import os
import struct
import time
from pathlib import Path

os.environ["XFORMERS_DISABLED"] = "1"
ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
t0 = time.time()
import torch  # noqa: E402

print("torch", torch.__version__, "import_s", round(time.time() - t0, 1), flush=True)
from mapanything.models import MapAnything  # noqa: E402

cfg = json.load(open(WEIGHTS / "config.json", encoding="utf-8"))
cfg["encoder_config"]["torch_hub_pretrained"] = False
t1 = time.time()
with torch.device("meta"):
    model = MapAnything(**cfg)
print("meta init s", round(time.time() - t1, 1), flush=True)
msd = model.state_dict()
with open(WEIGHTS / "model.safetensors", "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
ck = [k for k in h if k != "__metadata__"]
print("model state keys", len(msd), "ckpt keys", len(ck))
print("missing in ckpt", [k for k in msd if k not in ck][:20], len([k for k in msd if k not in ck]))
print("unexpected in ckpt", [k for k in ck if k not in msd][:20], len([k for k in ck if k not in msd]))
print("meta dtypes", {str(v.dtype) for v in msd.values()}, "nparams_M", sum(v.numel() for v in msd.values()) / 1e6)
