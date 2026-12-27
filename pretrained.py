from pathlib import Path
from functools import lru_cache
import hashlib
import os
import shutil
import tempfile
import threading

# Same upstream snapshot used by Anomalous_TTS. No network at module import.
REPO = "lj1995/GPT-SoVITS"
REVISION = "8f8857563c040d542de108a2c18b0425abd6c9c5"
FILES = {'chinese-hubert-base/config.json': (1449, 'c3e5060a1277e0f078cc6be9da4528a605dba6ece93018981fe2c820e5c7b103'),
 'chinese-hubert-base/preprocessor_config.json': (212, 'dcd684124d06722947939d41ea6ae58dbf10968c60a11a29f23ddc602c64a29b'),
 'chinese-hubert-base/pytorch_model.bin': (188811417, '24164f129c66499d1346e2aa55f183250c223161ec2770c0da3d3b08cf432d3c'),
 'chinese-roberta-wwm-ext-large/config.json': (963, '3d57de2fd7e80d0e5c8ff194f0bbb6baa10df7e43fc262a0cc71298a78b0a3e5'),
 'chinese-roberta-wwm-ext-large/pytorch_model.bin': (651225145, 'e53a693acc59ace251d143d068096ae0d7b79e4b1b503fa84c9dcf576448c1d8'),
 'chinese-roberta-wwm-ext-large/tokenizer.json': (268962, '173796956820ea27bd14f76bf28162607ff4254807e2948253eb5b46f5bb643b'),
 'gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt': (155315150,
                                                                            '732f94e63b148066e24c7f9d2637f3374083e637635f07fbdb695dee20ddbe1f'),
 'gsv-v2final-pretrained/s2D2333k.pth': (93534164, '8ae7fe8dd8c8f2e718de359e00edac88b0c71ab2fd10b07ad4cc45070eb8a836'),
 'gsv-v2final-pretrained/s2G2333k.pth': (106035259, '924fdccaa3c574bf139c25c9759aa1ed3b3f99e19a7c529ee996c2bc17663695'),
 'sv/pretrained_eres2netv2w24s4ep4.ckpt': (107528697, '4f5a0bf73c61eb41b174e1bb54e7ee3c83233892be8e0af1f187024e8e581a35'),
 'v2Pro/s2Dv2Pro.pth': (126431971, '257a7f36ae49e9ff08790d2cd3d398592530852caba810197f8606e884a52c54'),
 'v2Pro/s2Dv2ProPlus.pth': (126432639, '635cd84bf6f7f9b8d41c88c7106f81d782c794c61f931845214ea037b0c5bef2'),
 'v2Pro/s2Gv2Pro.pth': (162303657, '0f8ead815234365edf045c6d86370ed6e4f440e8195be77ff0ea72684ad406a5'),
 'v2Pro/s2Gv2ProPlus.pth': (200125741, 'd42a22bbbf65fb2bbdd45ad6a66841156977db45c7aabe0a6992ff378d9c7d3b')}
_lock = threading.Lock()


@lru_cache(maxsize=96)
def _digest(file, size, modified, changed):
    h = hashlib.sha256()
    with file.open("rb") as src:
        for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def valid(path, rel):
    try:
        stat = path.stat()
        size, sha = FILES[rel]
        return stat.st_size == size and _digest(path, size, stat.st_mtime_ns, stat.st_ctime_ns) == sha
    except FileNotFoundError:
        return False


def _fetch(rel, cache):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=REPO, filename=rel, revision=REVISION,
                                local_dir=str(cache), token=False))


def ensure(models, portable, interrupt=lambda: None):
    models = Path(models)
    target = models / "gpt_sovits" / "pretrained"
    sources = (models / "gpt_sovits_v2", Path(portable) / "GPT_SoVITS" / "pretrained_models")
    with _lock:
        for rel in FILES:
            interrupt()
            dest = target / rel
            if valid(dest, rel):
                continue
            if dest.exists():
                raise RuntimeError(f"Unexpected pretrained file: {dest}. Back it up and move it aside before retrying.")
            dest.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(prefix=".gsv-", dir=dest.parent) as stage:
                stage = Path(stage)
                tmp = stage / "checked.part"
                source = next((base / rel for base in sources if valid(base / rel, rel)), None)
                if source is None:
                    print(f"[GSV] Downloading {rel} from {REPO}", flush=True)
                    try:
                        source = _fetch(rel, stage / "hf")
                    except Exception as exc:
                        raise RuntimeError(f"Cannot install {rel}. Check Hugging Face access or copy the official file to {dest} and retry.") from exc
                else:
                    print(f"[GSV] Installing {rel} from {source}", flush=True)
                interrupt()
                shutil.copyfile(source, tmp)
                if not valid(tmp, rel):
                    raise RuntimeError(f"Pretrained file failed SHA-256 verification: {rel}. No file installed.")
                # Publish only fully checked bytes. Never replace another plugin's file.
                try:
                    if os.name == "nt":
                        tmp.rename(dest)
                    else:
                        os.link(tmp, dest)
                except FileExistsError:
                    if not valid(dest, rel):
                        raise
    return target
