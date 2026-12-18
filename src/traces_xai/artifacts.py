import hashlib
import importlib.metadata
import json
import os
from pathlib import Path


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)


def bind(directory, identity):
    directory = Path(directory)
    path = directory / "identity.json"
    identity = json.loads(json.dumps(identity, sort_keys=True, default=str))
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise RuntimeError(f"{directory}: input identity changed; choose a new output root")
    elif directory.exists() and any(directory.iterdir()):
        raise RuntimeError(f"{directory}: artifacts lack an identity; choose a new output root")
    else:
        write_json(path, identity)
    return directory


def input_identity(repo, data):
    repo, data = Path(repo), Path(data)
    code = hashlib.sha256()
    code_root = Path(__file__).resolve().parent.parent
    for base in (code_root / "traces_xai", code_root / "genai_models", repo / "configs"):
        for path in sorted(base.rglob("*")):
            if path.suffix in (".py", ".yaml"):
                code.update(str(path.relative_to(base.parent)).encode())
                code.update(path.read_bytes())
    versions = {}
    for package in ("torch", "torchvision", "diffusers", "transformers", "numpy", "scipy", "torch-fidelity", "lpips"):
        versions[package] = importlib.metadata.version(package)
    return {"implementation": code.hexdigest(), "environment": versions,
            "splits": {p.name: digest(p) for p in sorted((repo / "data/splits").glob("*.json"))},
            "prepared": digest(data / "cache/prepared.json")}
