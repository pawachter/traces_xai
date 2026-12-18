import json
import os
import urllib.request
import zipfile
from pathlib import Path

from traces_xai.artifacts import digest, write_json

DATA_URL = "https://phenobench.org/data/PhenoBench-v110.zip"
DATA_MD5 = "5168bba762053725890478432cdbdb1d"
SD = ("stable-diffusion-v1-5/stable-diffusion-v1-5", "451f4fe16113bff5a5d2269ed5ad43b0592e9a14")
FLUX = ("black-forest-labs/FLUX.2-klein-base-4B", "a3b4f4849157f664bdbc776fd7453c2783562f4d")
WEIGHTS = {
    "inception_v3_google-0cc3c7bd.pth": "https://download.pytorch.org/models/inception_v3_google-0cc3c7bd.pth",
    "alexnet-owt-7be5be79.pth": "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth",
    "resnet50-11ad3fa6.pth": "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
    "weights-inception-2015-12-05-6726825d.pth": "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth",
}
WEIGHT_SHA256 = {
    "inception_v3_google-0cc3c7bd.pth": "0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef",
    "alexnet-owt-7be5be79.pth": "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
    "resnet50-11ad3fa6.pth": "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",
    "weights-inception-2015-12-05-6726825d.pth": "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2",
}


def fetch(url, path, checksum, algorithm="sha256", prefix=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        got = digest(tmp, algorithm)
        if not (got.startswith(checksum) if prefix else got == checksum):
            tmp.unlink()
            raise RuntimeError(f"archive checksum mismatch: {url}")
        os.replace(tmp, path)
    got = digest(path, algorithm)
    if not (got.startswith(checksum) if prefix else got == checksum):
        raise RuntimeError(f"cached archive checksum mismatch: {path}")
    return got


def download(a):
    from huggingface_hub import snapshot_download
    data = Path(a.data_root)
    archive = data / "downloads/PhenoBench-v110.zip"
    fetch(DATA_URL, archive, DATA_MD5, "md5")
    target = data / "PhenoBench"
    marker = data / "dataset.json"
    if not marker.exists():
        if not (target / "train/images").is_dir():
            with zipfile.ZipFile(archive) as z:
                for entry in z.infolist():
                    path = (data / entry.filename).resolve()
                    if not path.is_relative_to(data.resolve()):
                        raise RuntimeError("dataset archive contains an unsafe path")
                z.extractall(data)
        if not (target / "train/images").is_dir():
            raise RuntimeError(f"unexpected archive layout in {data}")
        write_json(marker, {"version": "1.1.0", "archive_md5": DATA_MD5, "url": DATA_URL})
    todo = {}
    if "dif_unet" in a.models:
        # Only the fp32 safetensors the models load; the repository also holds .bin, fp16 and non-EMA copies.
        todo[SD] = ["model_index.json", "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
                    "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
                    "text_encoder/config.json", "text_encoder/model.safetensors", "tokenizer/*", "scheduler/*"]
    if "dif_dit" in a.models:
        todo[FLUX] = ["model_index.json", "transformer/*", "vae/*", "text_encoder/*", "tokenizer/*", "scheduler/*"]
    elif "gan_gat" in a.models:
        todo[FLUX] = ["vae/*"]
    assets = []
    for (repo, rev), patterns in todo.items():
        snapshot_download(repo, revision=rev, allow_patterns=patterns)
        assets.append({"repository": repo, "revision": rev, "patterns": patterns})
    checkpoint_dir = data / "torch_cache/hub/checkpoints"
    for name, url in WEIGHTS.items():
        sha = fetch(url, checkpoint_dir / name, WEIGHT_SHA256[name])
        assets.append({"file": name, "url": url, "sha256": sha})
    write_json(data / "assets.json", {"dataset": json.loads(marker.read_text()), "assets": assets})


def prepare(a):
    from genai_models.data import phenobench as pb, quadrants as q
    from genai_models.data.index import write_quadrants, build_index
    from traces_xai.artifacts import bind
    data, repo = Path(a.data_root), Path(os.environ["TRACES_REPO"])
    root, cache = data / "PhenoBench", data / "cache"
    for split, expected in pb.N_TILES.items():
        if len(pb.list_pairs(str(root), split)) != expected:
            raise RuntimeError(f"{split}: expected PhenoBench v1.1.0 with {expected} tiles")
    catalogue = q.catalogue(str(root))
    splits = q.draw_splits(catalogue)
    docs = {"quadrants": q.catalogue_doc(catalogue), "splits": q.splits_doc(catalogue, splits)}
    hashes = {}
    for key, doc in docs.items():
        path = repo / f"data/splits/{key}.json"
        if json.loads(path.read_text()) != json.loads(json.dumps(doc)):
            raise RuntimeError(f"{path.name} differs from this dataset")
        hashes[key] = digest(path)
    identity = {"splits": hashes, "limit": a.limit, "version": "1.1.0"}
    bind(cache, identity)
    if a.limit:
        from traces_xai.workers import subset
        splits = {k: subset(v, a.limit) for k, v in splits.items()}
    names = {n for ns in splits.values() for n in ns}
    cat = {e["name"]: e for e in catalogue if e["name"] in names}
    write_quadrants(str(root), str(cache), cat, workers=a.workers)
    build_index(str(cache), cat, splits, a.device)
    if "dif_dit" in a.models:
        import torch
        from genai_models.models.flux import encode_captions
        path = cache / "flux2_text.pt"
        if not path.exists():
            torch.save(encode_captions(*FLUX, device=a.device), path)
    write_json(cache / "prepared.json", {**identity, "names": sorted(names), "assets": digest(data / "assets.json")})
