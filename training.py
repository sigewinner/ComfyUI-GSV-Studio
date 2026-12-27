"""Dataset retention and epoch-aware voice training for workflow 01."""
import json
import re
import shutil
import math
import tempfile
from pathlib import Path
from . import nodes as core

NEW = "New audio"


def safe_file(root, path):
    return path.is_file() and path.resolve().is_relative_to(root.resolve())


def index_models(folder):
    found = {"s1": {}, "s2": {}}
    for stage, sub, glob, pattern in (
        ("s1", "GPT", "*.ckpt", r"[-_]e(\d+)$"),
        ("s2", "sovits", "*.pth", r"_e(\d+)(?:_s\d+)?$"),
    ):
        for f in sorted((folder/sub).glob(glob)):
            match = re.search(pattern, f.stem, re.I)
            if match and safe_file(folder, f):
                key = int(match[1])
                # Never guess between conflicting files for the same epoch.
                found[stage][key] = None if key in found[stage] else f
    return found


def sessions():
    options = {NEW: (None, 0, None, None, False)}
    base = core.roles()
    if not base.is_dir():
        return options
    for folder in sorted(base.iterdir()):
        if (not folder.is_dir() or folder.name.lower()=="pretrained"
                or not re.fullmatch(r"[\w-]{1,48}",folder.name)
                or folder.resolve().parent != base.resolve()):
            continue
        clips = folder/"slice"
        saved = (clips.is_dir() and clips.resolve().parent==folder.resolve()
                 and any(safe_file(folder, f) for f in clips.glob("*.wav")))
        pairs = index_models(folder)
        for epoch in sorted(pairs["s2"],reverse=True):
            gpt, sovits = pairs["s1"].get(epoch), pairs["s2"][epoch]
            if not sovits or not gpt:
                continue
            label = f"{folder.name} / Epoch {epoch}"
            if not saved:
                label += " + New audio"
            options[label] = (folder, epoch, sovits, gpt, saved)
        if saved:
            options[folder.name+" / Slice only"] = (folder, 0, None, None, True)
    return options


def version_of(path):
    with path.open("rb") as f:
        header = f.read(2)
    if header not in (b"05",b"06",b"PK"):
        raise ValueError("Unsupported SoVITS model. Use a Studio v2, v2Pro or v2ProPlus pair.")
    return {b"05":"v2Pro",b"06":"v2ProPlus",b"PK":"v2"}[header]


class TrainingSession(core.Chain):
    RETURN_TYPES = ("GSV_SESSION",)
    RETURN_NAMES = ("session",)
    DESCRIPTION = ("Select a folder and completed epoch to restore its clips and both models. "
                   "Slice only reuses WAVs from epoch zero. Missing transcripts are generated locally. Refresh after training.")
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":core.controls(dict(
            start_from=core.combo(list(sessions())),
            character_name=core.string("MyVoice"),
            additional_epochs=core.number(10,1,100),
            save_every=core.number(5,0,100),
            save_training_state=core.flag(True))),
            "optional":{"new_audio":("GSV_LABELS",{"lazy":True})}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def check_lazy_status(self,start_from,new_audio=None,**kw):
        item = sessions().get(start_from)
        if item and not item[-1] and new_audio is None:
            return ["new_audio"]
        return []

    def run(self,start_from,character_name,additional_epochs,save_every,save_training_state,new_audio=None):
        item = sessions().get(start_from)
        if not item:
            raise ValueError("Refresh and choose an available pair of trained checkpoints.")
        folder,start,s2,s1,saved = item
        if saved:
            clips = folder/"slice"
            if safe_file(folder,folder/"labels.json"):
                labels = json.loads((folder/"labels.json").read_text(encoding="utf-8-sig"))
            else:
                # Standalone WAV slices need transcripts, never another UVR or slicing pass.
                files = sorted(clips.glob("*.wav"))
                if len(files)<2 or any(not safe_file(folder,f) for f in files):
                    raise ValueError("Provide at least two local WAV clips in slice/.")
                (_,labels),_ = core.ASR().run(clips)
            if not isinstance(labels,dict) or not labels:
                raise ValueError("Empty or invalid labels.json.")
            for f,text in labels.items():
                if (Path(f).name!=f or not f.lower().endswith(".wav") or any(k in f for k in "\t\r\n:|") or not isinstance(text,str)
                        or not safe_file(folder,clips/f)):
                    raise ValueError(f"Missing or unsafe slice: {f}. Restore it before training.")
            annotations = (clips,labels)
        else:
            if new_audio is None:
                raise ValueError("Connect the audio preparation output and choose a recording.")
            annotations = new_audio
        return (dict(annotations=annotations,source=folder,start=start,s2=s2,s1=s1,saved=saved,
                     name=character_name.strip(),epochs=additional_epochs,interval=save_every,
                     save_state=save_training_state),)


class SessionReview(core.Review):
    fields = dict(session=("GSV_SESSION",), **{k:v for k,v in core.Check.fields.items() if k!="annotations"})
    DESCRIPTION = "Resume automatically uses the saved architecture. Choose Full training for a resumable pair."
    def run(self,session,**kw):
        src = session["source"]
        if session["s2"]:
            kw["version"] = version_of(session["s2"])
        if session["saved"] and not kw["reference_0_auto"] and (src/"session.json").is_file():
            key = json.loads((src/"session.json").read_text(encoding="utf8")).get("reference")
            if key in session["annotations"][1]:
                kw["reference_0_auto"] = list(session["annotations"][1]).index(key)+1
        result = super().run(session["annotations"],**kw)
        data = result["result"][0]
        data["session"] = session
        if data["stage"]=="Review only":
            return result
        if session["start"] and data["stage"]!="Full training":
            raise ValueError("Choose Full training to resume both saved models.")
        if len(data["labels"])<2:
            raise ValueError("At least two valid Mandarin clips are required.")
        return result


def reserve(data):
    s = data["session"]
    base = core.roles()
    base.mkdir(exist_ok=True,parents=True)
    src,start = s["source"],s["start"]
    count = math.ceil(s["epochs"]/(s["interval"] or s["epochs"]))
    # Includes generator, discriminator, scaled Adam buffers and GPT gradient accumulation.
    estimate = (3500 if s["save_state"] else 320)*count
    if data["stage"]=="SoVITS only":
        estimate = (2100 if s["save_state"] else 160)*count
    if shutil.disk_usage(base).free < (estimate+500)*1024**2:
        raise OSError(f"Allow about {estimate+500} MiB free. Increase save_every or disable save_training_state.")
    append = False
    if start and s["saved"] and safe_file(src,src/"labels.json"):
        pairs = index_models(src)
        latest = max([0,*pairs["s1"],*pairs["s2"]])
        later_state = any(int(m[1])>start for f in (src/"training_state").glob("*.pt")
                          if (m:=re.search(r"_e(\d+)$",f.stem)))
        append = (latest==start and not later_state and data["labels"]==s["annotations"][1]
                  and safe_file(src,src/"train_audio/reference.wav")
                  and (src/"train_audio/reference.wav").read_bytes()==(data["clips"]/data["ref"]).read_bytes())
    if append:
        for sub in ("GPT","sovits","training_state"):
            if not (src/sub).resolve().is_relative_to(src.resolve()):
                raise ValueError("The selected training folder contains an external link.")
        return src
    name = src.name if src else s["name"]
    if not re.fullmatch(r"[\w-]{1,48}",name) or re.fullmatch(r"CON|PRN|AUX|NUL|COM\d|LPT\d|pretrained",name,re.I):
        raise ValueError("Use a character name of 1 to 48 letters, numbers, hyphens or underscores.")
    with tempfile.TemporaryDirectory(dir=base,prefix=".dataset-") as tmp:
        folder = Path(tmp)/"voice"
        (folder/"slice").mkdir(parents=True)
        for clip in sorted(data["clips"].glob("*.wav")):
            if safe_file(data["clips"],clip):
                shutil.copyfile(clip,folder/"slice"/clip.name)
        (folder/"train_audio").mkdir()
        shutil.copyfile(folder/"slice"/data["ref"],folder/"train_audio/reference.wav")
        (folder/"train_audio/reference.txt").write_text(data["labels"][data["ref"]],encoding="utf8")
        (folder/"labels.json").write_text(json.dumps(data["labels"],ensure_ascii=False,indent=2),encoding="utf8")
        meta=dict(version=data["version"],reference=data["ref"],parent=src.name if src else None,start=start)
        (folder/"session.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf8")
        dest=base/name
        i=1
        while dest.exists():
            i+=1
            suffix=f"_{i:02d}"
            dest=base/(name[:48-len(suffix)]+suffix)
        folder.rename(dest)
    return dest


class SessionExtract(core.Features,core.Chain):
    CATEGORY = core.Chain.CATEGORY
    def run(self,dataset):
        data=dict(dataset)
        if data["stage"]!="Review only":
            dest=reserve(data)
            data.update(destination=dest,clips=dest/"slice")
        return super().run(data)


def train(stage,data,**params):
    s=data["session"]
    start=s["start"]
    params.update(version=data["version"],features=data["features"],start=start,epochs=s["epochs"],
                  save_every=s["interval"],save_state=s["save_state"],destination=data["destination"])
    mode="base"
    if start:
        params["initial"]=s[stage]
        state=s["source"]/"training_state"/f"{stage}_e{start}.pt"
        if safe_file(s["source"],state):
            params["resume_state"]=state
            mode="training state"
        else:
            mode="weights"
        if stage=="s2":
            steps=re.search(r"_s(\d+)$",s["s2"].stem)
            params["previous_steps"]=int(steps[1]) if steps else 0
    core.worker(stage,**params)
    return (dict(data,**{stage:mode}),)


class SessionAcoustic(core.Chain):
    fields={k:v for k,v in core.SoVITS.fields.items() if k not in ("epochs","save_every")}
    RETURN_TYPES,RETURN_NAMES=core.SoVITS.RETURN_TYPES,core.SoVITS.RETURN_NAMES
    def run(self,features,batch_size,fp16,learning_rate,text_lr_ratio):
        if features["stage"]=="Review only":
            return (features,)
        return train("s2",features,batch=batch_size,half=fp16,lr=learning_rate,text_lr=text_lr_ratio)


class SessionSemantic(core.Chain):
    fields={k:v for k,v in core.GPT.fields.items() if k not in ("epochs","save_every")}
    RETURN_TYPES,RETURN_NAMES=core.GPT.RETURN_TYPES,core.GPT.RETURN_NAMES
    def run(self,sovits_result,batch_size,fp16,DPO):
        if sovits_result["stage"]!="Full training":
            return (sovits_result,)
        return train("s1",sovits_result,batch=batch_size,half=fp16,dpo=DPO)


class SessionReport(core.Chain):
    fields=dict(weights=("GSV_PAIR",))
    RETURN_TYPES=("STRING",)
    RETURN_NAMES=("status",)
    def run(self,weights):
        s=weights["session"]
        msg=f"{weights['version']} | {len(weights['labels'])} clips | {weights['stage']}\n"
        if weights["stage"]!="Review only":
            dest=weights["destination"]
            end=s["start"]+s["epochs"]
            epochs=list(range(s["start"]+(s["interval"] or s["epochs"]),end,s["interval"] or s["epochs"]))+[end]
            pairs=index_models(dest)
            for stage in (["s2","s1"] if weights["stage"]=="Full training" else ["s2"]):
                if any(not pairs[stage].get(e) for e in epochs):
                    raise RuntimeError(f"Incomplete {stage} export. Check {dest}.")
                msg+=f"{stage} initialized from {weights[stage]}\n"
            msg+=(f"Epoch {s['start']} + {s['epochs']} = {end}\nSaved epochs: {epochs}\n"
                  f"{dest}\nRefresh the model list to continue.\n")
        return (msg+"\n"+weights["review"],)


NODES = {cls.__name__: (cls,label) for cls,label in [
    (TrainingSession,"Training Session"),(SessionReview,"Review Dataset"),
    (SessionExtract,"Extract Features"),(SessionAcoustic,"Train SoVITS"),
    (SessionSemantic,"Train GPT"),(SessionReport,"Check Saved Voice")]}
