"""ComfyUI nodes for the local GPT-SoVITS v2Pro portable build."""
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import folder_paths
from . import pretrained as _base_models
import numpy as np
import soundfile as sf
import torch
from comfy import model_management as mm
from comfy.utils import ProgressBar
from scipy.signal import resample_poly

def _portable_root():
    override = os.environ.get("GSV_PORTABLE")
    if override:
        return Path(override).expanduser().resolve()
    base = Path(folder_paths.base_path).resolve()
    bundle = "GPT-SoVITS-v2pro-20250604-nvidia50"
    local = base.parent / bundle
    if (local / "runtime/python.exe").is_file():
        return local
    if (len(base.parents) >= 3 and base.parent.name == "ComfyUI_windows_portable"
            and base.parents[1].name.startswith("ComfyUI_windows_portable")):
        return base.parents[2] / bundle
    return local


ROOT = _portable_root()
PY = ROOT / "runtime/python.exe"
STAGES = ["Review only", "Full training", "SoVITS only"]
VERSIONS = ["v2Pro", "v2", "v2ProPlus"]
MEDIA = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".mp4", ".mkv"}


def roles():
    return Path(folder_paths.models_dir) / "gpt_sovits"


def job(tag):
    base = Path(folder_paths.get_temp_directory()).resolve() / "gsv"
    base.mkdir(exist_ok=True, parents=True)
    return Path(tempfile.mkdtemp(prefix=tag + "_", dir=base))


import hashlib
from collections import OrderedDict

# Only retain references to successful ComfyUI temp jobs, never duplicate the audio.
_recent = OrderedDict()

def fingerprint(file):
    f = Path(file)
    info = f.stat()
    return str(f), info.st_size, info.st_mtime_ns

def cache_key(op, data):
    key = dict(data)
    for name in ("audio", "ref"):
        if name in key:
            audio = key[name]
            x = waveform(audio)
            key[name] = (audio["sample_rate"], x.shape, hashlib.sha256(np.ascontiguousarray(x)).hexdigest())
    if "weight" in key:
        key["weight"] = fingerprint(key["weight"])
    if "clips" in key:
        key["clips"] = [fingerprint(f) for f in sorted(Path(key["clips"]).glob("*.wav"))]
    if op == "split":
        weights = ROOT/"tools/uvr5/uvr5_weights"
        if key["method"]=="BS-RoFormer":
            key.pop("agg")
            key.pop("tta")
            key["model"] = fingerprint(next(weights.glob("model_bs_roformer_ep_317*.ckpt")))
        else:
            key.pop("overlap")
            key["model"] = fingerprint(weights/(key["method"]+".pth"))
    if op=="convert" and key.get("engine")=="Seed-VC 44k":
        backend=Path(__file__).with_name("seed_svc")
        key["implementation"]=fingerprint(backend/"singing.py")
        manifest=json.loads((backend/"weights.json").read_text(encoding="utf-8"))
        root=Path(os.environ.get("SEED_VC_HOME") or roles()/"pretrained"/"Seed-VC-44k")
        key["models"]=[fingerprint(root/f) for f in manifest if (root/f).is_file()]
    elif op in ("features","convert"):
        base = roles() / "pretrained"
        key["models"] = [fingerprint(f) for f in (base / rel for rel in _base_models.FILES) if f.is_file()]
    key["code"] = fingerprint(Path(__file__).with_name("worker.py"))
    return op,json.dumps(key,sort_keys=True,default=str)

def worker(op, path=None, **data):
    singing=op=="convert" and data.get("engine")=="Seed-VC 44k"
    if not singing and op in ("features", "convert", "s1", "s2", "speech"):
        _base_models.ensure(folder_paths.models_dir, ROOT, mm.throw_exception_if_processing_interrupted)
    outputs = {"split":("vocal.wav","back.wav"), "convert":("converted.wav",),
               "slice":("clips",), "asr":("labels.json",),
               "features":("2-name2text.txt","6-name2semantic.tsv","5-wav32k")}
    if op not in outputs:
        return execute_job(op,path,**data)
    key = cache_key(op,data)
    previous = _recent.get(key)
    if previous and all((previous/f).exists() for f in outputs[op]):
        _recent.move_to_end(key)
        if path and path!=previous:
            for f in ("source.wav","ref.wav"):
                (path/f).unlink(missing_ok=True)
            path.rmdir()
        print(f"[GSV] Reusing {op} result")
        return previous
    if op=="convert" and not singing:
        settings=json.loads(key[1])
        tuning={name:settings.pop(name) for name in ("pitch","semitones","gate")}
        raw_key=("decoded",json.dumps(settings,sort_keys=True))
        raw_job=_recent.get(raw_key)
        if raw_job and (raw_job/"decoded.wav").exists() and (raw_job/"source.wav").exists():
            print("[GSV] Reusing decoded vocals for pitch and gate adjustment")
            result=execute_job("retune",path,audio=raw_job/"source.wav",decoded=raw_job/"decoded.wav",**tuning)
            _recent[key]=result
            _recent.move_to_end(raw_key)
            if len(_recent)>48:
                _recent.popitem(last=False)
            return result
    for field,filename in (("audio","source.wav"),("ref","ref.wav")):
        if field in data:
            data[field]=save(path,data[field],filename)
    result = execute_job(op,path,**data)
    _recent[key] = result
    if op=="convert" and not singing:
        _recent[raw_key]=result
    while len(_recent)>48:
        _recent.popitem(last=False)
    return result

def execute_job(op, path=None, **data):
    if not PY.is_file():
        raise FileNotFoundError(f"Missing {PY}. Set GSV_PORTABLE to the portable installation folder.")
    path = path or job(op)
    cfg = path / (op + ".json")
    cfg.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf8")
    env = os.environ.copy()
    env["GSV_PRETRAINED_DIR"] = str((roles() / "pretrained").resolve())
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(key, None)
    # Keep compiled kernels outside the per-job temporary directory.
    kernels = Path(os.environ.get("LOCALAPPDATA",path.parent))/"GSVStudio"/"numba"
    env.update(PATH=str(PY.parent) + os.pathsep + env["PATH"], PYTHONUTF8="1",
               HF_HOME=str(path.parent / "hf"), NUMBA_CACHE_DIR=str(kernels),
               TEMP=str(path), TMP=str(path))
    if op in ("s1","s2") or (op in ("features","split","convert","speech") and torch.cuda.is_available()
                             and torch.cuda.mem_get_info()[0] < 3300 * 1024**2):
        mm.unload_all_models()
        mm.soft_empty_cache()
    bar = ProgressBar(100)
    bar.update_absolute(1)
    log = path / "worker.log"
    command = [str(PY), "-B", "-u", "-X", "utf8", str(Path(__file__).with_name("worker.py")), str(ROOT), str(cfg)]
    if op=="convert" and data.get("engine")=="Seed-VC 44k":
        command[-3]=str(Path(__file__).with_name("seed_svc")/"singing.py")
    if op=="split" and data.get("method")=="HP5_only_main_vocal":
        command[-3]=str(Path(__file__).with_name("hp5_local")/"hp5.py")
    with log.open("wb") as stream:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            last = 0
            while proc.poll() is None:
                mm.throw_exception_if_processing_interrupted()
                try:
                    done, total = map(int, (path / "progress").read_text().split())
                    percent = int(done * 99 / max(total, 1))
                    if percent > last:
                        bar.update_absolute(percent)
                        last = percent
                except (OSError, ValueError):
                    pass
                time.sleep(.18)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if proc.returncode:
        tail = log.read_text(encoding="utf8", errors="replace")[-1700:]
        raise RuntimeError(f"GPT-SoVITS {op} failed ({proc.returncode}). Log: {log}\n{tail}")
    bar.update_absolute(100)
    return path


def waveform(audio):
    x = audio["waveform"]
    if x.ndim != 3 or x.size(0) != 1 or x.size(1) > 2 or not x.size(2):
        raise ValueError("Connect one non-empty mono or stereo recording.")
    return x[0].detach().float().cpu().numpy()


def audio_out(x, sr):
    return {"waveform": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))[None], "sample_rate": sr}


def save(path, audio, name="source.wav"):
    file = path / name
    sf.write(file, waveform(audio).T, audio["sample_rate"], subtype="FLOAT")
    return file


def read(file):
    x, sr = sf.read(file, dtype="float32", always_2d=True)
    return audio_out(x.T, sr)


def number(d, lo, hi, step=1):
    return ("INT" if type(d) is int else "FLOAT", dict(default=d, min=lo, max=hi, step=step))


def flag(d):
    return ("BOOLEAN", {"default":d})


def combo(values):
    return (values,)


def string(d="", multi=False):
    return ("STRING", {"default":d, "multiline":multi, "dynamicPrompts":False})


class Node:
    CATEGORY = "GPT-SoVITS Studio"
    FUNCTION = "run"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":cls.fields}


def recordings():
    files = {}
    for key, base in (("raw", ROOT / "raw"), ("input", Path(folder_paths.get_input_directory()))):
        for file in sorted(base.rglob("*")):
            if file.is_file() and file.suffix.lower() in MEDIA and file.resolve().is_relative_to(base.resolve()):
                files[key + "/" + file.relative_to(base).as_posix()] = file
    return files


class Source(Node):
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("training_audio",)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"recording":combo(list(recordings()) or ["Connect audio"])},
                "optional":{"override_audio":("AUDIO",)}}
    @classmethod
    def IS_CHANGED(cls, recording, **kw):
        file = recordings().get(recording)
        return file.stat().st_mtime_ns if file else 0
    def run(self, recording, override_audio=None):
        if override_audio is not None:
            return (override_audio,)
        from comfy_extras.nodes_audio import load
        wave, sr = load(str(recordings()[recording]))
        return (dict(waveform=wave.unsqueeze(0), sample_rate=sr),)


class Trim(Node):
    fields = dict(audio=("AUDIO",), start_seconds=number(0.,0,36000,.1), duration_0_all=number(0.,0,36000,.1))
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("selection",)
    def run(self, audio, start_seconds, duration_0_all):
        sr = audio["sample_rate"]
        start = round(start_seconds*sr)
        end = start+round(duration_0_all*sr) if duration_0_all else None
        x = waveform(audio)[:,start:end]
        if x.shape[-1] < sr:
            raise ValueError("Select at least one second of audio.")
        return (audio_out(x, sr),)


def separate(audio, method, agg, overlap, tta):
    path = job("uvr")
    path = worker("split", path, audio=audio, method=method, agg=agg, overlap=overlap, tta=tta)
    return read(path/"vocal.wav"), read(path/"back.wav")


class Split(Node):
    fields = dict(audio=("AUDIO",), enabled=flag(True), model=combo(["BS-RoFormer","HP5_only_main_vocal","HP2_all_vocals"]),
                  bs_overlap=number(2,2,6), hp_strength=number(10,0,20), hp_tta=flag(False))
    RETURN_TYPES = ("AUDIO","AUDIO")
    RETURN_NAMES = ("vocals","instrumental")
    def run(self, audio, enabled, model, bs_overlap, hp_strength, hp_tta):
        if not enabled:
            return audio, audio_out(np.zeros_like(waveform(audio)),audio["sample_rate"])
        return separate(audio,model,hp_strength,bs_overlap,hp_tta)


class Echo(Node):
    fields = dict(vocals=("AUDIO",), enabled=flag(False),
                  echo_model=combo(["VR-DeEchoNormal","VR-DeEchoAggressive","VR-DeEchoDeReverb"]),
                  strength=number(10,0,20), tta=flag(False), wet_mix=number(.85,0,1,.05))
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("dry_vocals",)
    def run(self, vocals, enabled, echo_model, strength, tta, wet_mix):
        if not enabled or not wet_mix:
            return (vocals,)
        clean, residual = separate(vocals,echo_model,strength,2,tta)
        return (audio_out(waveform(clean)+(1-wet_mix)*waveform(residual),44100),)



class Denoise(Node):
    fields = dict(vocals=("AUDIO",), enabled=flag(False), reduction_db=number(8.,1,30,.5),
                  floor_db=number(-50.,-80,-20,1), track_noise=flag(False), highpass_hz=number(55,0,180))
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("clean_vocals",)
    DESCRIPTION = "Spectral denoising. Set highpass_hz to zero to disable the high-pass filter."
    def run(self, vocals, enabled, reduction_db, floor_db, track_noise, highpass_hz):
        if not enabled:
            return (vocals,)
        path = job("denoise")
        samples = waveform(vocals).shape[-1]
        filters = ["apad=pad_dur=0.2"]
        if highpass_hz:
            filters.append(f"highpass=f={int(highpass_hz)}")
        filters.append(f"afftdn=nr={float(reduction_db)}:nf={float(floor_db)}:tn={int(track_noise)}")
        filters.append(f"atrim=end_sample={samples}")
        target = path/"clean.wav"
        subprocess.run([str(PY.parent/"ffmpeg.exe"),"-nostdin","-v","error","-i",str(save(path,vocals)),
                        "-af",",".join(filters),"-c:a","pcm_f32le",str(target)],check=True,
                       creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        return (read(target),)


class Slice(Node):
    fields = dict(dry_vocals=("AUDIO",), threshold_db=number(-36,-80,-10), min_length_ms=number(3000,1500,8000),
                  gap_ms=number(250,40,1200), keep_silence_ms=number(300,40,1500),
                  max_seconds=number(9,4,14), normalize=number(.4,0,1,.05))
    RETURN_TYPES = ("GSV_CLIPS",)
    RETURN_NAMES = ("clips",)
    def run(self, dry_vocals, threshold_db, min_length_ms, gap_ms, keep_silence_ms, max_seconds, normalize):
        path = job("slice")
        path = worker("slice",path,audio=dry_vocals,threshold=threshold_db,min_ms=min_length_ms,
               gap_ms=gap_ms,keep_ms=keep_silence_ms,max_s=max_seconds,normalize=normalize)
        return (path/"clips",)


class ASR(Node):
    fields = dict(clips=("GSV_CLIPS",))
    RETURN_TYPES = ("GSV_LABELS","STRING")
    RETURN_NAMES = ("annotations","transcript")
    def run(self, clips):
        path = worker("asr", clips=clips)
        labels = json.loads((path/"labels.json").read_text(encoding="utf8"))
        lines = [f"{i}={s}" for i,s in enumerate(labels.values(),1)]
        return ((clips,labels),"\n".join(lines))


class Check(Node):
    fields = dict(annotations=("GSV_LABELS",), mode=(["Full training","SoVITS only","Review only"], {"default":"Full training"}), version=combo(VERSIONS),
                  reference_0_auto=number(0,0,99999), corrections=string("",True))
    RETURN_TYPES = ("GSV_TRAIN", "AUDIO")
    RETURN_NAMES = ("dataset","preview")
    @classmethod
    def VALIDATE_INPUTS(cls, mode):
        if mode in STAGES or mode in ("仅校对","完整训练","仅训练 SoVITS"):
            return True
        return "Select a valid training mode."

    def run(self, annotations, mode, version, reference_0_auto, corrections):
        mode = {'仅校对': 'Review only', '完整训练': 'Full training', '仅训练 SoVITS': 'SoVITS only'}.get(mode,mode)
        clips, raw = annotations
        labels = raw.copy()
        names = list(labels)
        for line in corrections.splitlines():
            if not line.strip():
                continue
            index, _, corrected = line.replace("＝","=").partition("=")
            if not index.strip().isdigit() or not 1<=int(index)<=len(names) or not corrected.strip():
                raise ValueError(f"Invalid correction: {line}. Use one number=text per line or 4=- to exclude clip 4.")
            labels[names[int(index)-1]] = corrected.strip()
        labels = {n:s for n,s in labels.items() if re.search(r"[\u3400-\u9fff]",s)}
        if not labels:
            raise ValueError("No Mandarin labels. Check the vocals or supply corrections.")
        ix = reference_0_auto
        if ix and (ix>len(names) or names[ix-1] not in labels):
            raise ValueError("The reference clip is missing or excluded.")
        ref = names[ix-1] if ix else min(labels,key=lambda n:abs(sf.info(clips/n).duration-5.0))
        return dict(clips=clips,labels=labels,version=version,stage=mode,ref=ref),read(clips/ref)


class Features(Node):
    fields = dict(dataset=("GSV_TRAIN",))
    RETURN_TYPES = ("GSV_FEATURES",)
    RETURN_NAMES = ("features",)
    def run(self, dataset):
        if dataset["stage"]==STAGES[0]:
            return (dataset,)
        if len(dataset["labels"])<2:
            raise ValueError("At least two valid Mandarin clips are required.")
        return (dict(dataset,features=worker("features",**{k:dataset[k] for k in ("labels","clips","version")})),)


class SoVITS(Node):
    fields = dict(features=("GSV_FEATURES",), epochs=number(6,1,100), batch_size=number(1,1,32), fp16=flag(True),
                  learning_rate=number(.0001,.00001,.001,.00001), text_lr_ratio=number(.4,0,1,.05),
                  save_every=number(0,0,100))
    RETURN_TYPES = ("GSV_S2",)
    RETURN_NAMES = ("sovits_result",)
    def run(self, features, epochs, batch_size, fp16, learning_rate, text_lr_ratio, save_every):
        if features["stage"]==STAGES[0]:
            return (features,)
        path = worker("s2",version=features["version"],features=features["features"],epochs=epochs,
                      batch=batch_size,half=fp16,lr=learning_rate,text_lr=text_lr_ratio,save_every=save_every)
        return (dict(features,s2=path),)


class GPT(Node):
    fields = dict(sovits_result=("GSV_S2",), epochs=number(8,1,100), batch_size=number(2,1,32), fp16=flag(True),
                  DPO=flag(False), save_every=number(0,0,100))
    RETURN_TYPES = ("GSV_PAIR",)
    RETURN_NAMES = ("weights",)
    def run(self, sovits_result, epochs, batch_size, fp16, DPO, save_every):
        if sovits_result["stage"]!=STAGES[1]:
            return (sovits_result,)
        path = worker("s1",version=sovits_result["version"],features=sovits_result["features"],epochs=epochs,
                      batch=batch_size,half=fp16,dpo=DPO,save_every=save_every)
        return (dict(sovits_result,s1=path),)


class Export(Node):
    fields = dict(weights=("GSV_PAIR",), character_name=string("MyVoice"))
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    def run(self, weights, character_name):
        data = weights
        text = f"{data['version']}  |  Mandarin clips: {len(data['labels'])}\nReference: {data['ref']}\n{data['labels'][data['ref']]}\n"
        if data["stage"]==STAGES[0]:
            return (text+"Review only. Check the transcript, then select Full training or SoVITS only and run again.",)
        name = character_name.strip()
        if not re.fullmatch(r"[\w-]{1,48}",name) or re.fullmatch(r"CON|PRN|AUX|NUL|COM\d|LPT\d",name,re.I):
            raise ValueError("Use 1 to 48 letters, numbers, hyphens or underscores.")
        base = roles()
        base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base,prefix=".export_") as folder:
            temp = Path(folder)
            for key,sub,pattern in (("s2","sovits","voice_e*.pth"),("s1","GPT","voice-e*.ckpt")):
                if key not in data:
                    continue
                files = list(data[key].glob(pattern))
                if not files:
                    raise RuntimeError(f"Missing training results in {data[key]}")
                (temp/sub).mkdir()
                for file in files:
                    shutil.copyfile(file,temp/sub/file.name.replace("voice",name,1))
            (temp/"train_audio").mkdir()
            shutil.copyfile(data["clips"]/data["ref"],temp/"train_audio/reference.wav")
            (temp/"train_audio/reference.txt").write_text(data["labels"][data["ref"]],encoding="utf8")
            (temp/"labels.json").write_text(json.dumps(data["labels"],ensure_ascii=False,indent=2),encoding="utf8")
            dest = base/name
            count = 1
            while dest.exists():
                count += 1
                dest = base/f"{name}_{count:02d}"
            temp.rename(dest)
        return (text+data["stage"]+" complete\n"+str(dest)+"\nRefresh the model list and select the new character.",)


def weights():
    found = {}
    locations = [("ComfyUI",roles())] + [("Portable",p) for p in ROOT.glob("SoVITS_weights*") if p.is_dir()]
    for group,base in locations:
        for f in sorted(base.rglob("*.pth")):
            if f.is_file() and f.resolve().is_relative_to(base.resolve()):
                rel = f.relative_to(base)
                if group=="ComfyUI" and (rel.parts[0].lower()=="pretrained" or rel.parts[0].startswith(".") or (len(rel.parts)>2 and rel.parts[-2].lower() not in ("sovits","sovits_weights"))):
                    continue
                found[group + "/" + (rel.as_posix() if group=="ComfyUI" else f.relative_to(ROOT).as_posix())] = f
    return found


class Character(Node):
    RETURN_TYPES = ("GSV_ROLE","AUDIO")
    RETURN_NAMES = ("character","reference")
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"checkpoint":combo(list(weights()) or ["No checkpoints"])},
                "optional":{"reference_audio":("AUDIO",)}}
    @classmethod
    def IS_CHANGED(cls, checkpoint, **kw):
        file = weights().get(checkpoint)
        return file.stat().st_mtime_ns if file else 0
    def run(self, checkpoint, reference_audio=None):
        file = weights().get(checkpoint)
        if file is None:
            raise ValueError("Choose a trained SoVITS .pth checkpoint.")
        if reference_audio is None:
            root = file.parent.parent if file.parent.name.lower() in ("sovits","sovits_weights") else file.parent
            ref = next(iter(sorted((root/"train_audio").glob("*.wav"))),None)
            if ref is None and checkpoint.startswith("ComfyUI/"):
                ref = next(iter(sorted(root.rglob("*.wav"))), None)
            if ref is None:
                raise ValueError("Connect a reference recording or put a WAV file in train_audio.")
            reference_audio = read(ref)
        return (file,reference_audio),reference_audio


class Convert(Node):
    fields = dict(vocals=("AUDIO",), character=("GSV_ROLE",), pitch_follow=number(.9,0,1,.05), semitones=number(0.,-12,12,.5),
                  mandarin_asr=flag(False), chunk_seconds=number(10,4,20), gate_db=number(-43,-80,-15),
                  noise_scale=number(.28,0,1,.01), random_seed=number(42,0,2147483647),
                  ref_start_seconds=number(0.,0,3600,.1), ref_duration_seconds=number(8.,1,15,.1))
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("converted_vocals",)
    DESCRIPTION = "Experimental singing conversion using source semantics, SoVITS and pitch tracking."
    def run(self, vocals, character, pitch_follow, semitones, mandarin_asr, chunk_seconds, gate_db, noise_scale, random_seed, ref_start_seconds, ref_duration_seconds):
        weight,ref = character
        path = job("vc")
        path = worker("convert",path,weight=weight,audio=vocals,ref=ref,
               pitch=pitch_follow,semitones=semitones,asr=mandarin_asr,chunk=chunk_seconds,gate=gate_db,noise=noise_scale,
               seed=random_seed,ref_start=ref_start_seconds,ref_len=ref_duration_seconds)
        return (read(path/"converted.wav"),)


class Mix(Node):
    fields = dict(converted_vocals=("AUDIO",), instrumental=("AUDIO",), vocal_db=number(1.,-40,18,.5),
                  include_instrumental=flag(True), instrumental_db=number(0.,-60,18,.5), ceiling_db=number(-1.,-12,0,.1))
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("mix",)
    def run(self, converted_vocals, instrumental, vocal_db, include_instrumental, instrumental_db, ceiling_db):
        x,y = waveform(converted_vocals),waveform(instrumental)
        a,b = converted_vocals["sample_rate"],instrumental["sample_rate"]
        if a!=b:
            g = math.gcd(a,b)
            x = bounded_resample(x,b//g,a//g)
        if abs(x.shape[-1]-y.shape[-1])>b//20:
            raise ValueError("Vocals and instrumental differ by over 50 ms. Check the selected range.")
        x = np.pad(x,((0,0),(0,max(0,y.shape[-1]-x.shape[-1]))))[:,:y.shape[-1]]
        mix = x*10**(vocal_db/20)
        if include_instrumental:
            mix = mix+y*10**(instrumental_db/20)
        mix *= min(1.,10**(ceiling_db/20)/max(1e-8,np.max(np.abs(mix))))
        return (audio_out(mix,b),)


NODES = {
    Source: "Training Audio",
    Trim: "Trim Audio",
    Split: "Vocal Separation",
    Echo: "Remove Reverb",
    Denoise: "Noise Reduction",
    Slice: "Slice Speech",
    ASR: "Mandarin ASR",
    Check: "Review and Train",
    Features: "Extract Features",
    SoVITS: "Train SoVITS",
    GPT: "Train GPT",
    Export: "Save Character",
    Character: "Load Character",
    Convert: "Singing Voice Conversion",
    Mix: "Mix Vocals",
}
NODE_CLASS_MAPPINGS = {"GSVStudio"+k.__name__:k for k in NODES}
NODE_DISPLAY_NAME_MAPPINGS = {key:"GSV · "+NODES[cls] for key,cls in NODE_CLASS_MAPPINGS.items()}


WEB_DIRECTORY = "./web"


# Compact workflow nodes. Keep the individual processors available for custom graphs.
for processor in NODES:
    processor.CATEGORY = "GPT-SoVITS Studio/Advanced"


def advanced(spec, tooltip):
    return spec[0], {**(spec[1] if len(spec)>1 else {}), "advanced":True, "tooltip":tooltip}


def english_label(name, fallback):
    if name.isascii():
        return name
    # Local display aliases keep the media selector readable without renaming recordings.
    number = re.match(r"^\d+",name)
    return fallback+" "+(number.group() if number else hashlib.sha256(name.encode()).hexdigest()[:6])


def library():
    items = {}
    for key,file in recordings().items():
        if key.startswith("input/") and file.name.isascii() and key.isascii():
            label = key[6:]
        else:
            folder = Path(key).parent
            group = " / ".join(english_label(part,"Folder") for part in folder.parts[1:])
            title = english_label(file.stem,"Recording")
            label = (group+" / " if group else "")+title+file.suffix.lower()
        if label in items:
            label = f"{label} ({hashlib.sha256(key.encode()).hexdigest()[:6]})"
        items[label] = key
    return items


def voices():
    choices = {}
    for key,file in weights().items():
        name = file.parent.parent.name if file.parent.name.lower() in ("sovits","sovits_weights") else file.stem
        title = english_label(name,"Voice")
        match = re.search(r"_e(\d+)(?:_s\d+)?$",file.stem)
        if match:
            title += " / Epoch "+match.group(1)
        if title in choices:
            title += " / "+hashlib.sha256(key.encode()).hexdigest()[:6]
        choices[title]=key
    return choices


class StudioInput(Node):
    RETURN_TYPES = ("GSV_TRACK",)
    RETURN_NAMES = ("track",)
    DESCRIPTION = "Choose a recording or upload audio. Select Off for clean speech. Use Advanced for trimming and cleanup."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":dict(
            file=combo(list(library()) or ["Upload audio"]),
            separation=combo(["Off","BS-RoFormer","Lead vocal","All vocals"]),
            start=advanced(number(0.,0,36000,.1),"Start time in seconds."),
            duration=advanced(number(0.,0,36000,.1),"Duration in seconds. Zero selects the rest of the recording."),
            cleanup=advanced(combo(["Off","Denoise","De-reverb","Both"]),"Optional cleanup after separation."),
        )}

    @classmethod
    def IS_CHANGED(cls,file,**kw):
        key=library().get(file)
        return Source.IS_CHANGED(key) if key else 0

    def run(self,file,separation,start=0.,duration=0.,cleanup="Off"):
        key=library().get(file)
        if not key:
            raise ValueError("Choose an available audio file or upload a new recording.")
        recording=Source().run(key)[0]
        clip=Trim().run(recording,start,duration)[0]
        models={"Lead vocal":"HP5_only_main_vocal","All vocals":"HP2_all_vocals"}
        if separation=="Off":
            voice,back=clip,None
        else:
            voice,back=separate(clip,models.get(separation,separation),10,2,False)
        if cleanup in ("De-reverb","Both"):
            voice=Echo().run(voice,True,"VR-DeEchoNormal",10,False,.85)[0]
        if cleanup in ("Denoise","Both"):
            voice=Denoise().run(voice,True,8.,-50.,False,55)[0]
        return ((voice,back),)


class StudioTrain(Node):
    fields=dict(
        track=("GSV_TRACK",),
        name=string("MyVoice"),
        mode=(["Full training","SoVITS only","Review only"], {"default":"Full training"}),
        corrections=advanced(string("",True),"One correction per line: number=text. Use 4=- to exclude clip 4."),
        reference=advanced(number(0,0,99999),"Clip number. Zero selects automatically."),
        version=advanced(combo(VERSIONS),"Pretrained voice model."),
        voice_epochs=advanced(number(6,1,100),"SoVITS training epochs."),
        gpt_epochs=advanced(number(8,1,100),"GPT epochs for Full training."),
    )
    RETURN_TYPES=("STRING",)
    RETURN_NAMES=("report",)
    DESCRIPTION="Run Review only first. Inspect the transcript in the next node. Choose Full training to save both checkpoints."

    def run(self,track,name,mode,corrections="",reference=0,version="v2Pro",voice_epochs=6,gpt_epochs=8):
        if mode!=STAGES[0] and (not re.fullmatch(r"[\w-]{1,48}",name.strip()) or re.fullmatch(r"CON|PRN|AUX|NUL|COM\d|LPT\d",name.strip(),re.I)):
            raise ValueError("Choose a valid character name before training.")
        clips=Slice().run(track[0],-36,3000,250,300,9,.4)[0]
        annotations,transcript=ASR().run(clips)
        dataset=Check().run(annotations,mode,version,reference,corrections)[0]
        if mode==STAGES[0]:
            lines=[f"{i}. {dataset['labels'].get(key,'[excluded]')}" for i,key in enumerate(annotations[1],1)]
            ref=list(annotations[1]).index(dataset["ref"])+1
            return (f"Review only   /   {len(dataset['labels'])} clips   /   Reference {ref}\n\n"+"\n".join(lines),)
        features=Features().run(dataset)[0]
        acoustic=SoVITS().run(features,voice_epochs,1,True,.0001,.4,0)[0]
        pair=GPT().run(acoustic,gpt_epochs,2,True,False,0)[0]
        return Export().run(pair,name)


class StudioVoice(Node):
    RETURN_TYPES=("GSV_RENDER",)
    RETURN_NAMES=("stems",)
    DESCRIPTION="Choose a trained voice. Keep semitones at zero for the original key."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":dict(
            track=("GSV_TRACK",),
            voice=combo(list(voices()) or ["Train a voice first"]),
            semitones=number(0.,-12,12,.5),
            pitch_follow=advanced(number(.9,0,1,.05),"How closely to follow the original melody."),
            reference=advanced(combo(["Automatic"]+list(library())),"Use the character reference or select another recording."),
            mandarin_asr=advanced(flag(False),"Enable transcription for Mandarin vocals. This adds processing time."),
            gate_db=advanced(number(-43,-80,-15),"Suppress low-level noise below this level."),
        )}

    @classmethod
    def IS_CHANGED(cls,voice,reference="Automatic",**kw):
        key=voices().get(voice)
        stamp=Character.IS_CHANGED(key) if key else 0
        if reference!="Automatic":
            return (stamp,StudioInput.IS_CHANGED(reference))
        if key:
            file=weights()[key]
            folder=file.parent.parent if file.parent.name.lower() in ("sovits","sovits_weights") else file.parent
            return (stamp,tuple(fingerprint(f) for f in sorted((folder/"train_audio").glob("*.wav"))))
        return stamp

    def run(self,track,voice,semitones,pitch_follow=.9,reference="Automatic",mandarin_asr=False,gate_db=-43):
        key=voices().get(voice)
        if key is None:
            raise ValueError("Choose a trained voice. Refresh the model list after training.")
        ref=None if reference=="Automatic" else Source().run(library()[reference])[0]
        role=Character().run(key,ref)[0]
        vocals,back=track
        converted=Convert().run(vocals,role,pitch_follow,semitones,mandarin_asr,10,gate_db,.28,42,0.,8.)[0]
        return ((converted,back),)


class StudioOutput(Node):
    OUTPUT_NODE=True
    RETURN_TYPES=()
    DESCRIPTION="Save and preview the result in output/audio/gsv."
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":dict(
            stems=("GSV_RENDER",),
            output=combo(["Full mix","Vocals only"]),
            vocal_db=advanced(number(1.,-40,18,.5),"Vocal gain in dB."),
            backing_db=advanced(number(0.,-60,18,.5),"Instrumental gain in dB."),
            format=advanced(combo(["FLAC","MP3","Opus"]),"File format."),
        ),"hidden":{"prompt":"PROMPT","extra_pnginfo":"EXTRA_PNGINFO"}}

    def run(self,stems,output,vocal_db=1.,backing_db=0.,format="FLAC",prompt=None,extra_pnginfo=None):
        from types import SimpleNamespace
        from comfy_api.latest import UI
        voice,back=stems
        if back is None:
            back=voice
            output="Vocals only"
        audio=Mix().run(voice,back,vocal_db,output=="Full mix",backing_db,-1.)[0]
        context=SimpleNamespace(hidden=SimpleNamespace(prompt=prompt,extra_pnginfo=extra_pnginfo))
        saved=UI.AudioSaveHelper.get_save_audio_ui(audio,"audio/gsv/cover",context,format=format.lower())
        return {"ui":saved.as_dict(),"result":()}


for node,label in ((StudioInput,"Audio Input"),(StudioTrain,"Train Voice"),(StudioVoice,"Change Voice"),(StudioOutput,"Save Audio")):
    key="GSV"+node.__name__
    NODE_CLASS_MAPPINGS[key]=node
    NODE_DISPLAY_NAME_MAPPINGS[key]="GSV · "+label


def bounded_resample(x,up,down):
    # Old Windows SciPy overflows the 32-bit intermediate n_in*up.
    # Align starts on the rational sample grid and discard both FIR halos.
    if up==down:
        return x
    n=x.shape[-1]
    stride=max(1, min(1048576, (1<<29)//up)//down)*down
    if n<=stride:
        return resample_poly(x,up,down,axis=-1)
    pad=down*32
    out=np.empty((*x.shape[:-1],(n*up+down-1)//down),dtype=x.dtype)
    for i in range(0,n,stride):
        start=max(0,i-pad)
        chunk=resample_poly(x[...,start:i+stride+pad],up,down,axis=-1)
        left=(i-start)//down*up
        part=out[...,i//down*up:(i+stride)//down*up]
        part[...]=chunk[...,left:left+part.shape[-1]]
    return out


# Modular graphs: only the payload travels over cables. Parameters remain editable.
def controls(specs):
    result={}
    for key,spec in specs.items():
        kind=spec[0]
        if isinstance(kind,list) or kind in ('STRING','BOOLEAN','INT','FLOAT'):
            opts=dict(spec[1]) if len(spec)>1 else {}
            opts.update(socketless=True)
            result[key]=(kind,opts)
        else:
            result[key]=spec
    return result

class Chain(Node):
    CATEGORY="GPT-SoVITS Studio/Modular"
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":controls(cls.fields)}

class Recording(Chain):
    RETURN_TYPES=("AUDIO",)
    RETURN_NAMES=("audio",)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":controls(dict(file=combo(list(library()) or ["Upload audio"])))}
    @classmethod
    def IS_CHANGED(cls,file,**kw):
        return StudioInput.IS_CHANGED(file)
    def run(self,file):
        if file not in library():
            raise ValueError("Select a recording.")
        return Source().run(library()[file])

class Cut(Chain,Trim):
    pass

class Separate(Chain):
    fields=dict(Split.fields,model=combo(["HP5_only_main_vocal","HP2_all_vocals","BS-RoFormer"]))
    RETURN_TYPES=("GSV_STEMS",)
    RETURN_NAMES=("stems",)
    def run(self,audio,enabled,**kw):
        return (Split().run(audio,True,**kw) if enabled else (audio,None),)

def with_payload(cls,n,**inputs):
    return {**inputs,**dict(list(cls.fields.items())[n:])}

class Dry(Chain):
    fields=with_payload(Echo,1,stems=("GSV_STEMS",))
    RETURN_TYPES=("GSV_STEMS",)
    RETURN_NAMES=("stems",)
    def run(self,stems,**kw):
        return ((Echo().run(stems[0],**kw)[0],stems[1]),)

class Clean(Chain):
    fields=with_payload(Denoise,1,stems=("GSV_STEMS",))
    RETURN_TYPES=("GSV_STEMS",)
    RETURN_NAMES=("stems",)
    def run(self,stems,**kw):
        return ((Denoise().run(stems[0],**kw)[0],stems[1]),)

class Segments(Chain,Slice):
    fields=with_payload(Slice,1,stems=("GSV_STEMS",))
    def run(self,stems,**kw):
        return Slice().run(stems[0],**kw)

class Transcribe(Chain,ASR):
    RETURN_TYPES=("GSV_LABELS",)
    RETURN_NAMES=("annotations",)
    def run(self,clips):
        return ASR().run(clips)[:1]

class Review(Chain,Check):
    RETURN_TYPES=("GSV_TRAIN",)
    RETURN_NAMES=("dataset",)
    def run(self,annotations,**kw):
        dataset,preview=Check().run(annotations,**kw)
        dataset["review"]="\n".join(f"{i}={dataset['labels'].get(k,'[excluded]')}" for i,k in enumerate(annotations[1],1))
        from comfy_api.latest import UI
        from types import SimpleNamespace
        ctx=SimpleNamespace(hidden=SimpleNamespace(prompt=None,extra_pnginfo=None))
        return {"ui":UI.PreviewAudio(preview,cls=ctx).as_dict(),"result":(dataset,)}

class Extract(Chain,Features): pass
class Acoustic(Chain,SoVITS): pass
class Semantic(Chain,GPT): pass
class SaveVoice(Chain,Export):
    def run(self,weights,character_name):
        report=Export().run(weights,character_name)[0]
        return (report+"\n\n"+weights.get("review",""),)

class SelectVoice(Chain):
    RETURN_TYPES=("GSV_PERFORMANCE",)
    RETURN_NAMES=("performance",)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":controls(dict(stems=("GSV_STEMS",),voice=combo(list(voices()) or ["Train a voice first"]),reference=combo(["Automatic"]+list(library()))))}
    @classmethod
    def IS_CHANGED(cls,voice,reference,**kw):
        return StudioVoice.IS_CHANGED(voice,reference)
    def run(self,stems,voice,reference):
        ref=None if reference=="Automatic" else Source().run(library()[reference])[0]
        role=Character().run(voices()[voice],ref)[0]
        return ((stems,role),)

class Singing(Chain):
    fields=with_payload(Convert,2,performance=("GSV_PERFORMANCE",))
    RETURN_TYPES=("GSV_COVER",)
    RETURN_NAMES=("cover",)
    def run(self,performance,**kw):
        (vocals,back),role=performance
        return ((Convert().run(vocals,role,**kw)[0],back),)

class Balance(Chain,Mix):
    fields=with_payload(Mix,2,cover=("GSV_COVER",))
    def run(self,cover,**kw):
        voice,back=cover
        if back is None:
            back=voice
            kw["include_instrumental"]=False
        return Mix().run(voice,back,**kw)

class Render(Chain):
    fields=dict(mix=("AUDIO",),format=combo(["FLAC","MP3","Opus"]))
    OUTPUT_NODE=True
    RETURN_TYPES=()
    @classmethod
    def INPUT_TYPES(cls):
        return {**super().INPUT_TYPES(),"hidden":{"prompt":"PROMPT","extra_pnginfo":"EXTRA_PNGINFO"}}
    def run(self,mix,format,prompt=None,extra_pnginfo=None):
        from types import SimpleNamespace
        from comfy_api.latest import UI
        ctx=SimpleNamespace(hidden=SimpleNamespace(prompt=prompt,extra_pnginfo=extra_pnginfo))
        saved=UI.AudioSaveHelper.get_save_audio_ui(mix,"audio/gsv/cover",ctx,format=format.lower())
        return {"ui":saved.as_dict(),"result":()}

for cls,title in [(Recording,"Recording"),(Cut,"Trim Audio"),(Separate,"Vocal Separation"),
                  (Dry,"Remove Reverb"),(Clean,"Noise Reduction"),(Segments,"Slice Speech"),
                  (Transcribe,"Transcribe"),(Review,"Review Dataset"),(Extract,"Extract Features"),
                  (Acoustic,"Train SoVITS"),(Semantic,"Train GPT"),(SaveVoice,"Save Voice"),
                  (SelectVoice,"Select Voice"),(Singing,"Singing Voice Conversion"),
                  (Balance,"Mix Vocals"),(Render,"Save Audio")]:
    key="GSVPath"+cls.__name__
    NODE_CLASS_MAPPINGS[key]=cls
    NODE_DISPLAY_NAME_MAPPINGS[key]="GSV - "+title

class UnpackSaveStems:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"stems": ("GSV_STEMS",), "output_directory": ("STRING", {"default": ""}), "filename_prefix": ("STRING", {"default": "stems"})}}
    RETURN_TYPES = ("AUDIO", "AUDIO")
    RETURN_NAMES = ("vocals", "instrumental")
    FUNCTION = "run"
    CATEGORY = "GPT-SoVITS Studio/Modular"
    OUTPUT_NODE = True
    def run(self, stems, output_directory, filename_prefix):
        if len(stems) != 2 or stems[0] is None or stems[1] is None:
            raise ValueError("Stems must contain vocals and instrumental. Enable vocal separation.")
        root = Path(folder_paths.get_output_directory())
        directory = Path(output_directory.strip()).expanduser() if output_directory.strip() else root / "audio" / "gsv" / "stems"
        if not directory.is_absolute():
            directory = root / directory
        directory.mkdir(parents=True, exist_ok=True)
        prefix = Path(filename_prefix.strip()).name or "stems"
        if prefix in (".", ".."):
            raise ValueError("Choose a valid filename prefix.")
        index = 1
        while any((directory / f"{prefix}_{index:05d}_{name}.wav").exists() for name in ("vocals", "instrumental")):
            index += 1
        for name, audio in zip(("vocals", "instrumental"), stems):
            sf.write(directory / f"{prefix}_{index:05d}_{name}.wav", waveform(audio).T, audio["sample_rate"], subtype="FLOAT")
        return (stems[0], stems[1])
NODE_CLASS_MAPPINGS["GSVUnpackSaveStems"] = UnpackSaveStems
NODE_DISPLAY_NAME_MAPPINGS["GSVUnpackSaveStems"] = "GSV - Unpack and Save Stems"


# Native audio workflows. Keep old graph IDs loadable for previously saved files.
for _key,_cls in NODE_CLASS_MAPPINGS.items():
    _cls.DEPRECATED = _key not in {
        'GSVPathTranscribe','GSVPathReview','GSVPathExtract','GSVPathAcoustic',
        'GSVPathSemantic','GSVPathSaveVoice'
    }

class AudioProcessor(Chain):
    DEPRECATED=False
    RETURN_TYPES=('AUDIO',)
    RETURN_NAMES=('audio',)

class VocalSeparation(AudioProcessor):
    fields=dict(Split.fields,model=combo(['HP5_only_main_vocal','HP2_all_vocals','BS-RoFormer']))
    RETURN_TYPES=('AUDIO','AUDIO')
    RETURN_NAMES=('vocals','instrumental')
    def run(self,audio,**options):
        return Split().run(audio,**options)

class RemoveReverb(AudioProcessor):
    fields=with_payload(Echo,1,audio=('AUDIO',))
    def run(self,audio,**options):
        return Echo().run(audio,**options)

class NoiseReduction(AudioProcessor):
    fields=with_payload(Denoise,1,audio=('AUDIO',))
    def run(self,audio,**options):
        return Denoise().run(audio,**options)

class SliceSpeech(AudioProcessor):
    fields=with_payload(Slice,1,audio=('AUDIO',))
    RETURN_TYPES=('GSV_CLIPS',)
    RETURN_NAMES=('clips',)
    def run(self,audio,**options):
        return Slice().run(audio,**options)

class VoiceModel(AudioProcessor):
    RETURN_TYPES=('GSV_ROLE',)
    RETURN_NAMES=('voice',)
    @classmethod
    def INPUT_TYPES(cls):
        return {'required':controls(dict(voice=combo(list(voices()) or ['Train a voice first']))),
                'optional':{'reference_audio':('AUDIO',)}}
    @classmethod
    def IS_CHANGED(cls,voice,**kw):
        return StudioVoice.IS_CHANGED(voice)
    def run(self,voice,reference_audio=None):
        key=voices().get(voice)
        if not key:
            raise ValueError('Refresh the model list and select a trained voice.')
        role=Character().run(key,reference_audio)[0]
        return (role,)

class SingingConversion(AudioProcessor):
    DESCRIPTION = ("Seed-VC uses the target reference recording and the source melody. "
                   "Disconnect reference_audio to use the selected voice's own recording. "
                   "GPT-SoVITS uses the selected SoVITS weights.")
    fields=with_payload(Convert,2,audio=('AUDIO',),voice=('GSV_ROLE',))
    for field in ("pitch_follow","mandarin_asr","noise_scale"):
        fields[field]=advanced(fields[field],"GPT-SoVITS 32k only. Seed-VC follows the input melody directly.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":controls(cls.fields),"optional":controls(dict(
            engine=(["Seed-VC 44k","GPT-SoVITS 32k"],{"tooltip":"Seed-VC uses reference audio. GPT-SoVITS uses trained weights."}),
            diffusion_steps=advanced(number(32,4,60),"Seed-VC only. Start at 32 steps.")))}

    def run(self,audio,voice,engine="Seed-VC 44k",diffusion_steps=32,**options):
        if engine=="GPT-SoVITS 32k":
            return Convert().run(audio,voice,**options)
        if engine!="Seed-VC 44k":
            raise ValueError("Unknown singing engine.")
        _,ref=voice
        path=worker("convert",job("vc"),audio=audio,ref=ref,engine=engine,
                    semitones=options["semitones"],chunk=options["chunk_seconds"],
                    gate=options["gate_db"],seed=options["random_seed"],
                    ref_start=options["ref_start_seconds"],ref_len=options["ref_duration_seconds"],
                    diffusion_steps=diffusion_steps)
        return (read(path/"converted.wav"),)

for cls,title in [(VocalSeparation,'Vocal Separation'),(RemoveReverb,'Remove Reverb'),
        (NoiseReduction,'Noise Reduction'),(SliceSpeech,'Slice Speech'),
        (VoiceModel,'Select Voice'),(SingingConversion,'Singing Voice Conversion')]:
    key='GSVAudio'+cls.__name__
    NODE_CLASS_MAPPINGS[key]=cls
    NODE_DISPLAY_NAME_MAPPINGS[key]='GSV - '+title

# Standalone text to speech. Uses the same (checkpoint, reference AUDIO) as Singing Conversion.
def speech_files(weight):
    weight=Path(weight)
    folder=weight.parent.parent if weight.parent.name.lower() in ("sovits","sovits_weights") else weight.parent
    def epoch(f):
        m=re.search(r"[-_]e(\d+)",f.stem,re.I)
        return (int(m.group(1)) if m else 0,f.stat().st_mtime_ns)
    checkpoints=[f for f in (folder/"GPT").glob("*.ckpt") if f.is_file() and f.resolve().is_relative_to(folder.resolve())]
    selected=re.search(r"_e(\d+)(?:_s\d+)?$",weight.stem)
    if selected:
        same=[f for f in checkpoints if re.search(r"[-_]e"+selected[1]+r"$",f.stem)]
        if same:
            checkpoints=same
    return max(checkpoints,key=epoch,default=None),folder/"train_audio"


class TextToSpeech(AudioProcessor):
    DESCRIPTION="Speak text with the portable GPT-SoVITS engine. Auto prefers the matching GPT epoch, then the latest checkpoint, or the v2 base GPT for SoVITS-only voices."
    @classmethod
    def INPUT_TYPES(cls):
        languages=["Chinese","Chinese + English","English","Japanese","Auto"]
        settings=controls(dict(
            language=combo(languages),
            speed=number(1.,.5,2.,.05),
            pause=number(.3,.05,2.,.05),
            random_seed=number(42,0,2147483647),
            gpt=advanced(combo(["Auto","Trained only","Base"]),"Use the character's GPT or the shared v2 base."),
            ref_language=advanced(combo(languages),"Language of the reference recording."),
            reference_text=advanced(string(""),"Optional transcript for a custom reference. Empty uses matching training text if available."),
            top_k=advanced(number(15,1,100),"Sampling candidates."),
            top_p=advanced(number(1.,.05,1.,.05),"Cumulative sampling probability."),
            temperature=advanced(number(1.,.1,2.,.05),"Sampling temperature.")))
        return {"required":{"text":("STRING",{"forceInput":True}),"voice":("GSV_ROLE",),**settings}}

    @classmethod
    def IS_CHANGED(cls,voice=None,**kw):
        if voice is None:return ""
        gpt,refs=speech_files(voice[0])
        return tuple(fingerprint(f) for f in ([gpt] if gpt else [])+sorted(refs.glob("*.txt")))

    def run(self,text,voice,language,speed,pause,random_seed,gpt,ref_language,reference_text,top_k,top_p,temperature):
        if not text.strip():
            raise ValueError("Enter text in the Script node.")
        weight,reference=voice
        trained,refs=speech_files(weight)
        if gpt=="Trained only" and trained is None:
            raise ValueError("This character has no GPT checkpoint. Choose Auto or run Full training.")
        base=roles()/"pretrained/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
        checkpoint=base if gpt=="Base" or trained is None else trained
        x=waveform(reference)
        sr=reference["sample_rate"]
        if x.shape[-1]<sr or np.std(x)<1e-5:
            raise ValueError("Provide a clear reference voice, ideally 3 to 10 seconds long.")
        prompt=reference_text.strip()
        if not prompt:
            first=next(iter(sorted(refs.glob("*.wav"))),None)
            if first and first.with_suffix(".txt").is_file() and np.array_equal(waveform(read(first)),x):
                prompt=first.with_suffix(".txt").read_text(encoding="utf-8-sig").strip()
        mono=x.mean(axis=0)
        if len(mono)>10*sr:
            mono=mono[:9*sr]
            prompt=""
        elif len(mono)<3*sr:
            mono=np.pad(mono,(0,3*sr-len(mono)+sr//10))
        path=job("speech")
        ref=save(path,audio_out(mono[None],sr),"reference.wav")
        worker("speech",path,gpt=checkpoint,sovits=weight,ref=ref,prompt=prompt,
               language=language,ref_language=ref_language,text=text.strip(),speed=speed,pause=pause,
               seed=random_seed,top_k=top_k,top_p=top_p,temperature=temperature)
        return (read(path/"speech.wav"),)

NODE_CLASS_MAPPINGS["GSVAudioTextToSpeech"]=TextToSpeech
NODE_DISPLAY_NAME_MAPPINGS["GSVAudioTextToSpeech"]="GSV - Text to Speech"

from .training import NODES as _training_nodes
for _id, (_class, _title) in _training_nodes.items():
    NODE_CLASS_MAPPINGS["GSV"+_id] = _class
    NODE_DISPLAY_NAME_MAPPINGS["GSV"+_id] = "GSV - "+_title


def seedvc_references():
    base = roles().resolve()
    choices = {}
    if not base.is_dir():
        return choices
    for folder in sorted(base.iterdir()):
        if (folder.name.startswith(".") or folder.name.lower() == "pretrained" or
                not folder.is_dir() or not folder.resolve().is_relative_to(base)):
            continue
        def candidates():
            yield folder / "train_audio" / "reference.wav"
            yield folder / "reference.wav"
            yield folder / "audio" / "主参考音频.wav"
            for d in (folder/"train_audio", folder/"audio", folder, folder/"slice"):
                if d.is_dir() and d.resolve().is_relative_to(folder.resolve()):
                    yield from sorted(d.glob("*.wav"))
        for wav in candidates():
            if wav.is_file() and wav.resolve().is_relative_to(folder.resolve()):
                try:
                    info = sf.info(str(wav))
                except (OSError, RuntimeError, ValueError):
                    continue
                if info.duration >= 1:
                    choices[folder.name] = wav
                    break
    return choices


class SeedVCReference(AudioProcessor):
    DESCRIPTION = "Load a character's reference WAV. Use Load Audio instead for a manual recording."
    RETURN_NAMES = ("reference_audio",)
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":controls(dict(voice=combo(list(seedvc_references()) or ["Add a reference WAV"])))}
    @classmethod
    def IS_CHANGED(cls,voice):
        wav = seedvc_references().get(voice)
        return str(fingerprint(wav)) if wav else float("nan")
    def run(self,voice):
        wav = seedvc_references().get(voice)
        if not wav:
            raise ValueError("Add a clean 4-10 second WAV to models/gpt_sovits/<voice>/train_audio/reference.wav and refresh. Or connect Load Audio directly to Seed-VC.")
        return (read(wav),)


class SeedVC44k(AudioProcessor):
    DESCRIPTION = "Convert isolated vocals using reference audio. No character checkpoint is needed."
    fields = dict(audio=("AUDIO",), reference_audio=("AUDIO",),
                  semitones=number(0.,-12,12,.5),
                  diffusion_steps=number(32,4,60),
                  chunk_seconds=advanced(number(16,4,20),"Reduce if GPU memory is low."),
                  gate_db=advanced(number(-48,-80,-15),"Lower the gate for quieter vocals."),
                  random_seed=advanced(number(42,0,2147483647),"Noise seed."),
                  ref_start_seconds=advanced(number(0.,0,3600,.1),"Reference start time."),
                  ref_duration_seconds=advanced(number(8.,1,15,.1),"Use 4-10 seconds of clean solo voice."))
    def run(self,audio,reference_audio,**options):
        return SingingConversion().run(audio,(None,reference_audio),engine="Seed-VC 44k",**options)


NODE_CLASS_MAPPINGS.update(GSVSeedVCReference=SeedVCReference,GSVSeedVC44k=SeedVC44k)
NODE_DISPLAY_NAME_MAPPINGS.update(GSVSeedVCReference="GSV - Voice Reference",GSVSeedVC44k="GSV - Seed-VC Singing 44k")
