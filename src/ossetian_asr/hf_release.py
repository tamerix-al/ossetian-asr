"""Build, smoke-test and publish the small native E3.3 adapter release."""

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .hub_inference import sha256, validate_release
from .mms import MODEL_ID, ADAPTER, SAMPLE_RATE

ASSETS = ("config.json", "preprocessor_config.json", "tokenizer_config.json",
          "special_tokens_map.json", "vocab.json")
PUBLIC_FILES = {"release.json", "adapter.oss.safetensors", *ASSETS, "README.md", "LICENSE",
                "LICENSE-CODE", "DATA_PROVENANCE.md", "requirements.txt", "inference.py", "mms.py",
                "smoke_test.json"}


def build(root, output, repo_id=None):
    root, output = Path(root), Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new staging folder: {output}")
    results = root / "results"
    run = json.loads((results / "e3.3/run_config.json").read_text(encoding="utf-8-sig"))
    selection = json.loads((results / "e3.3/best_checkpoint/selection.json").read_text(encoding="utf-8-sig"))
    if run["experiment"] != "e3.3" or run["model"] != MODEL_ID or run["adapter"] != ADAPTER or selection["epoch"] != 7:
        raise ValueError("Not the selected E3.3 checkpoint")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(results / "e3.3/best_checkpoint/adapter.oss.safetensors", output / "adapter.oss.safetensors")
    # These are data/config files only; base weights are never copied.
    from huggingface_hub import hf_hub_download
    origins = {}
    for name in ASSETS:
        source = results / "e3_final/processor" / name
        try:
            if name == "config.json":
                raise FileNotFoundError(name)
            shutil.copyfile(source, output / name)
            origins[name] = "saved_e3_final_processor"
        except (FileNotFoundError, OSError):
            source = hf_hub_download(MODEL_ID, name, revision=run["revision"], cache_dir=output.parent / ".hf-metadata")
            shutil.copyfile(source, output / name)
            origins[name] = "pinned_base_model"
    encoder = json.loads((output / "vocab.json").read_text(encoding="utf-8-sig"))[ADAPTER]
    tokenizer_config = json.loads((output / "tokenizer_config.json").read_text(encoding="utf-8-sig"))
    pad = tokenizer_config["pad_token"]
    pad = pad["content"] if isinstance(pad, dict) else pad
    config = json.loads((output / "config.json").read_text(encoding="utf-8-sig"))
    config.update(vocab_size=len(encoder), target_lang=ADAPTER, pad_token_id=encoder[pad], _name_or_path=MODEL_ID)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    tokenizer_config["target_lang"] = ADAPTER
    tokenizer_config.pop("name_or_path", None)
    (output / "tokenizer_config.json").write_text(json.dumps(tokenizer_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # This file's location is stable for local editable installs and Colab copies.
    source_package = Path(__file__).parent
    project = source_package.parents[1]
    template = project / "hf"
    for name in ("README.md", "LICENSE", "LICENSE-CODE", "DATA_PROVENANCE.md", "requirements.txt"):
        shutil.copyfile(template / name, output / name)
    if repo_id:
        card = output / "README.md"
        card.write_text(card.read_text(encoding="utf-8").replace("YOUR_USERNAME/mms-ossetian-asr-e33", repo_id), encoding="utf-8")
    shutil.copyfile(source_package / "hub_inference.py", output / "inference.py")
    shutil.copyfile(source_package / "mms.py", output / "mms.py")
    manifest = {"format": "mms-native-adapter-v1", "base_model": MODEL_ID,
                "base_revision": run["revision"], "adapter": ADAPTER, "sample_rate": SAMPLE_RATE,
                "checkpoint_epoch": 7, "decoder": "greedy", "lm_included": False, "repo_id": repo_id,
                "trainable_parameters": run["trainable_parameter_count"],
                "cv_archive_sha256": run["archive_sha256"],
                "oral_train_sha256": "0fb6aef4d368e1f86aaa8ecbac1b4d7dec7f3362756266e6cd2abe800a4a9c89",
                "asset_origins": origins,
                "files": {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()}}
    (output / "release.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    validate_release(output)
    print("HF staging ready:", output)
    return output


def smoke(folder, audio, device="cpu", *, repo_revision=None):
    from .hub_inference import load_model
    model = load_model(str(folder), device=device, revision=repo_revision)
    prediction = model.transcribe_file(audio)
    result = {"tested_at_utc": datetime.now(timezone.utc).isoformat(), "model": str(folder),
              "base_revision": model.manifest["base_revision"], "device": device,
              "audio_sha256": sha256(audio), "audio_file": "not_distributed",
              "inference_succeeded": True, "prediction_characters": len(prediction),
              "release_manifest_sha256": sha256(model.folder / "release.json"),
              "adapter_sha256": model.manifest["files"]["adapter.oss.safetensors"]}
    # Do not publish a private test transcript, personal filename or local path.
    if Path(str(folder)).is_dir():
        result["model"] = "local_release"
        (Path(folder) / "smoke_test.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print("Prediction:", prediction)
    return result


def publish(folder, repo_id=None, *, public=False, audio=None, device="cpu"):
    folder = Path(folder)
    manifest = validate_release(folder)
    extras = {p.name for p in folder.iterdir()} - PUBLIC_FILES
    if extras:
        raise ValueError(f"Unexpected files in release staging: {sorted(extras)}")
    record = json.loads((folder / "smoke_test.json").read_text())
    if (not record.get("inference_succeeded") or record["adapter_sha256"] != sha256(folder / "adapter.oss.safetensors")
            or record.get("release_manifest_sha256") != sha256(folder / "release.json")):
        raise ValueError("Run a real smoke test on this adapter before publication")
    if public and audio is None:
        raise ValueError("Public release requires --audio for an actual load from the uploaded HF commit")
    from huggingface_hub import HfApi
    api = HfApi()
    account = api.whoami()["name"]
    repo_id = repo_id or manifest.get("repo_id") or f"{account}/mms-ossetian-asr-e33"
    if manifest.get("repo_id") and manifest["repo_id"] != repo_id:
        raise ValueError("Repository differs from the prepared Model Card")
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    commit = api.upload_folder(repo_id=repo_id, folder_path=str(folder), repo_type="model",
                               allow_patterns=sorted(PUBLIC_FILES), commit_message="Release E3.3 acoustic adapter with pinned MMS and Greedy inference")
    # Visibility is only changed by this explicit user-selected flag.
    if public:
        smoke(repo_id, audio, device, repo_revision=commit.oid)
        api.update_repo_visibility(repo_id=repo_id, private=False, repo_type="model")
    print("Repository:", f"https://huggingface.co/{repo_id}")
    print("Commit:", commit.oid)
    return repo_id, commit.oid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    builder = commands.add_parser("build")
    builder.add_argument("--root", type=Path, required=True)
    builder.add_argument("--output", type=Path, required=True)
    builder.add_argument("--repo-id")
    tester = commands.add_parser("smoke")
    tester.add_argument("--model", required=True)
    tester.add_argument("--audio", type=Path, required=True)
    tester.add_argument("--device", default="cpu")
    tester.add_argument("--revision")
    uploader = commands.add_parser("publish")
    uploader.add_argument("--folder", type=Path, required=True)
    uploader.add_argument("--repo-id")
    uploader.add_argument("--public", action="store_true", help="Make repo public; review DATA_PROVENANCE.md first")
    uploader.add_argument("--audio", type=Path)
    uploader.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.stage == "build":
        build(args.root, args.output, args.repo_id)
    elif args.stage == "smoke":
        smoke(args.model, args.audio, args.device, repo_revision=args.revision)
    else:
        publish(args.folder, args.repo_id, public=args.public, audio=args.audio, device=args.device)


if __name__ == "__main__":
    main()
