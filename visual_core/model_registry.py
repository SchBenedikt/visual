"""Pinned, safetensors-only models. Explicit download; no network during inference."""

import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

MODELS = {
    "open_vocabulary_owl": (
        "google/owlv2-base-patch16-ensemble",
        "cfd3195ba4ea9592eec887ded089f4c08eff231d",
    ),
    "segmentation": ("facebook/sam2.1-hiera-tiny", "de431c4043854a71d8101e17995dfe596bf101a5"),
    "generative": (
        "florence-community/Florence-2-base",
        "00921df66db728a9ceb750f5eca43e5c203a2051",
    ),
    "detector": ("PekingU/rtdetr_r50vd", "df939e661d8c52e80608d1ec566561aabd25a4e7"),
    "semantic": ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"),
    "detector_fast": ("PekingU/rtdetr_r18vd", "ac77a11ff0170a41b771c03264987f8ce2b0d753"),
    "detector_v2": ("PekingU/rtdetr_v2_r50vd", "282494075698cab9faa1096ae26856890030c817"),
    "open_vocabulary": (
        "IDEA-Research/grounding-dino-tiny",
        "a2bb814dd30d776dcf7e30523b00659f4f141c71",
    ),
}
REQUIRED_MODELS = ("detector", "semantic")
DEFAULT_MODELS = (
    *REQUIRED_MODELS,
    "open_vocabulary",
    "open_vocabulary_owl",
    "generative",
    "segmentation",
)
DETECTORS = ("detector", "detector_fast", "detector_v2")


def checksum(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(root, key):
    repo, rev = MODELS[key]
    dest = Path(root) / repo.split("/")[-1]
    dest.mkdir(parents=True, exist_ok=True)
    with urlopen(
        f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true", timeout=60
    ) as r:
        metadata = json.load(r)
    if metadata["sha"] != rev:
        raise RuntimeError("Unexpected revision")
    files = {}
    for entry in metadata["siblings"]:
        name = entry["rfilename"]
        if "/" in name or not (
            name.endswith(".json")
            or name.endswith(".safetensors")
            or name in {"tokenizer.model", "vocab.txt", "merges.txt"}
        ):
            continue
        target = dest / name
        lfs = entry.get("lfs") or {}
        expected = lfs.get("sha256")
        if not target.is_file() or not expected or checksum(target) != expected:
            temp = None
            try:
                with tempfile.NamedTemporaryFile(dir=dest, delete=False) as w:
                    temp = Path(w.name)
                    with urlopen(
                        f"https://huggingface.co/{repo}/resolve/{rev}/{name}", timeout=120
                    ) as r:
                        while chunk := r.read(1024 * 1024):
                            w.write(chunk)
                if expected and checksum(temp) != expected:
                    raise RuntimeError("Model checksum mismatch")
                if entry.get("size") is not None and temp.stat().st_size != entry["size"]:
                    raise RuntimeError("Model size mismatch")
                os.replace(temp, target)
            finally:
                if temp:
                    temp.unlink(missing_ok=True)
        files[name] = {"sha256": checksum(target), "size": target.stat().st_size}
    if "model.safetensors" not in files:
        raise RuntimeError("No safetensors weights found")
    manifest = {"model": repo, "revision": rev, "files": files}
    tmp = dest / "visual-manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    os.replace(tmp, dest / "visual-manifest.json")
    return dest


def verify(root, key):
    repo, rev = MODELS[key]
    dest = Path(root) / repo.split("/")[-1]
    manifest = json.loads((dest / "visual-manifest.json").read_text())
    if manifest["model"] != repo or manifest["revision"] != rev:
        raise RuntimeError("Wrong model or version; explicit migration required")
    if "model.safetensors" not in manifest["files"]:
        raise RuntimeError("Missing weights")
    for name, info in manifest["files"].items():
        if Path(name).name != name:
            raise RuntimeError("Invalid manifest filename")
        file = dest / name
        if file.stat().st_size != info["size"] or checksum(file) != info["sha256"]:
            raise RuntimeError("Invalid model checksum")
    return dest


def ensure(root, key):
    """Fetch missing pinned weights, but fail closed on invalid installed data."""
    repo, _ = MODELS[key]
    manifest = Path(root) / repo.split("/")[-1] / "visual-manifest.json"
    if not manifest.exists():
        return download(root, key)
    return verify(root, key)
