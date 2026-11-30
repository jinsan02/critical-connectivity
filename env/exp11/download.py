"""EXP-11 MVP: Pythia-160M-deduped 공개 체크포인트 8개 받기 + LFS sha256 대조."""

import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "EleutherAI/pythia-160m-deduped"
REVS = [f"step{s}" for s in (0, 128, 256, 512, 1000, 2000, 4000, 16000)]
CACHE = Path(r"C:\exp11\hf")
api = HfApi()
out = {}
for rev in REVS:
    info = {f.path: f for f in api.list_repo_tree(REPO, revision=rev, expand=True)}
    files = ["config.json", "model.safetensors"]
    if rev == "step16000":
        files += ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]
    for name in files:
        p = Path(hf_hub_download(REPO, name, revision=rev, cache_dir=CACHE))
        rec = {"path": str(p), "size": p.stat().st_size}
        lfs = getattr(info[name], "lfs", None)
        if lfs is not None:
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while chunk := f.read(1 << 24):
                    h.update(chunk)
            rec["sha256"] = h.hexdigest()
            rec["sha256_ok"] = rec["sha256"] == lfs.sha256
        out[f"{rev}/{name}"] = rec
        print(rev, name, rec["size"], rec.get("sha256_ok", "-"), flush=True)
    out[f"{rev}/_commit"] = api.model_info(REPO, revision=rev).sha
Path(r"C:\exp11\manifest.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("끝", all(v.get("sha256_ok", True) for k, v in out.items() if isinstance(v, dict)))
