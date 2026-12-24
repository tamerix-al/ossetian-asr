"""Read-only anonymous verification of the public, pinned E3.3 release."""
import json
import urllib.request
from pathlib import Path
from urllib.parse import quote

from ossetian_asr.hub_inference import validate_release, sha256
from ossetian_asr.hf_release import PUBLIC_FILES

repo = "tamerix/mms-ossetian-asr-e33"
metadata = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=30))
assert metadata["private"] is False and metadata["gated"] is False
commit = metadata["sha"]
folder = Path("dist") / ("hf-public-" + commit[:12])
folder.mkdir(parents=True, exist_ok=True)
def get(name):
    url = f"https://huggingface.co/{repo}/resolve/{commit}/{quote(name)}"
    with urllib.request.urlopen(url, timeout=45) as response:
        content = response.read()
    (folder / name).write_bytes(content)
    print("Downloaded:", name, len(content), flush=True)
get("release.json")
manifest = json.loads((folder / "release.json").read_text())
assert set(manifest["files"]) <= PUBLIC_FILES
for name in manifest["files"]:
    get(name)
validate_release(folder)
get("smoke_test.json")
smoke = json.loads((folder / "smoke_test.json").read_text())
assert smoke["inference_succeeded"] is True
assert smoke["adapter_sha256"] == sha256(folder / "adapter.oss.safetensors")
assert smoke["release_manifest_sha256"] == sha256(folder / "release.json")
print(json.dumps({"repo": repo, "commit": commit, "public": True,
                  "hashes_verified": len(manifest["files"]), "recorded_smoke_test": smoke,
                  "local_snapshot": str(folder)}, indent=2))
