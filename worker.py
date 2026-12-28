"""Local worker for the 20250604 v2Pro portable distribution (Python 3.9)."""
import os
import time
started=time.monotonic()
import json
import sys
import math
import re
from pathlib import Path
from functools import lru_cache

ROOT = Path(sys.argv[1]).resolve()
REQUEST = Path(sys.argv[2]).resolve()
JOB = REQUEST.parent
CFG = json.loads(REQUEST.read_text(encoding="utf-8-sig"))
TARGET = ROOT / "GPT_SoVITS"
PRE = Path(os.environ.get("GSV_PRETRAINED_DIR") or Path(__file__).resolve().parents[2] / "models" / "gpt_sovits" / "pretrained")
print("GPT-SoVITS base:", PRE)
UVR = ROOT / "tools/uvr5/uvr5_weights"
os.chdir(ROOT)
sys.path[:0] = [str(ROOT), str(TARGET), str(ROOT / "tools/uvr5"), str(TARGET / "eres2net")]
os.environ.update(version=CFG.get("version","v2"), HF_HUB_OFFLINE="1",
                  GRADIO_ANALYTICS_ENABLED="False", TRANSFORMERS_OFFLINE="1",
                  TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_TELEMETRY="1")
if REQUEST.stem not in ("slice","retune"):
    (JOB/"progress").write_text("1 100",encoding="ascii")
    print("Loading audio libraries and PyTorch",flush=True)
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, butter, sosfiltfilt
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter, uniform_filter1d
if REQUEST.stem not in ("slice","retune"):
    import torch
    torch.set_num_threads(min(6,os.cpu_count() or 2))
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    no_grad = torch.no_grad
else:
    no_grad = lambda: lambda f: f

def progress(n, total):
    (JOB/"progress").write_text(f"{n} {total}", encoding="ascii")
    print(f"[{REQUEST.stem} +{time.monotonic()-started:.1f}s] {n}/{total}", flush=True)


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

def resample(x, a, b):
    g=math.gcd(a,b)
    return bounded_resample(x,b//g,a//g) if a!=b else x

def read(name, sr, stereo=False):
    x, rate=sf.read(str(name), dtype="float32", always_2d=True)
    x=x.T
    if not stereo:
        x=x.mean(axis=0)
    elif len(x)==1:
        x=np.repeat(x,2,axis=0)
    else:
        x=x[:2]
    return np.ascontiguousarray(resample(x,rate,sr))

def write(name,x,sr=44100):
    if not np.isfinite(x).all():
        raise ValueError("Non-finite audio samples")
    sf.write(str(JOB/name),x.T,sr,subtype="FLOAT")

def fit(x,n):
    if x.shape[-1]>=n:
        return x[...,:n]
    return np.pad(x,[(0,0)]*(x.ndim-1)+[(0,n-x.shape[-1])])

def split():
    progress(4,100)
    x=read(CFG["audio"],44100,True)
    method=CFG["method"]
    if method=="BS-RoFormer":
        from bsroformer import Roformer_Loader
        path=next(UVR.glob("model_bs_roformer_ep_317*.ckpt"))
        engine=Roformer_Loader(str(path),str(path.with_suffix(".yaml")),DEVICE,False)
        engine.config["inference"].update(batch_size=1,num_overlap=CFG["overlap"])
        engine.model.eval()
        import psutil
        if psutil.virtual_memory().available<3*1024**3:
            engine.config["audio"]["chunk_size"]=176400
        step=engine.config["audio"]["chunk_size"]//CFG["overlap"]
        total=max(1,math.ceil(x.shape[-1]/step)+2*CFG["overlap"]-2)
        seen=0
        def report(module,args,output):
            nonlocal seen
            seen+=len(args[0])
            progress(10+min(85,85*seen//total),100)
        hook=engine.model.register_forward_hook(report)
        try:
            for attempt in range(3):
                try:
                    vocal=engine.demix_track(engine.model,torch.from_numpy(x),DEVICE)["vocals"]
                    break
                except torch.cuda.OutOfMemoryError:
                    if attempt==2:
                        raise
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                engine.config["audio"]["chunk_size"]//=2
                seen=0
                total*=2
                print("Reducing separation window after GPU memory pressure")
        finally:
            hook.remove()
    else:
        from vr import AudioPre, AudioPreDeEcho
        echo=method.startswith("VR-")
        cls=AudioPreDeEcho if echo else AudioPre
        engine=cls(CFG["agg"],str(UVR/(method+".pth")),DEVICE,False,CFG["tta"])
        progress(25,100)
        # Bound the four-band spectrogram workspace, reusing one loaded model.
        n=x.shape[-1]
        size=44100*32
        count=math.ceil(n/size)
        edges=[round(i*n/count) for i in range(count+1)]
        vocal=np.empty_like(x)
        gain=max(1,np.abs(x).max()*1.04)
        fade=4410
        for i,(a,b) in enumerate(zip(edges,edges[1:])):
            l=max(0,a-44100)
            r=min(n,b+44100)
            write("uvr.wav",x[:,l:r]/gain)
            engine._path_audio_(str(JOB/"uvr.wav"),None,str(JOB/"b"),"wav")
            piece=fit(read(next(JOB.glob("b/vocal_uvr*.wav")),44100,True),r-l)
            end=min(n,b+fade)
            if i:
                t=np.linspace(0,1,fade*2,dtype=np.float32)
                vocal[:,a-fade:a+fade]*=1-t
                vocal[:,a-fade:a+fade]+=piece[:,a-l-fade:a-l+fade]*t
                a+=fade
            vocal[:,a:end]=piece[:,a-l:end-l]
            progress(25+70*(i+1)//count,100)
    vocal=fit(vocal,x.shape[-1])
    write("vocal.wav",vocal)
    write("back.wav",x-vocal)

def slice_audio():
    from tools.slicer2 import Slicer
    x=read(CFG["audio"],32000)
    if np.max(np.abs(x))<0.0001:
        raise ValueError("The training audio is silent.")
    x=x*min(8,0.94/np.max(np.abs(x)))
    slicer=Slicer(32000,CFG["threshold"],CFG["min_ms"],CFG["gap_ms"],10,CFG["keep_ms"])
    clips=JOB/"clips"
    clips.mkdir(exist_ok=True)
    count=0
    for part in slicer.slice(x):
        chunk=part[0] if isinstance(part,list) else part
        # Avoid slicing a long continuous utterance at a loud syllable.
        limit=CFG["max_s"]*32000
        while len(chunk):
            cut=len(chunk)
            if cut>limit:
                end=min(limit,len(chunk)-32000)
                beg=max(32000,end-48000)
                energy=np.mean(chunk[beg:end][:((end-beg)//640)*640].reshape(-1,640)**2,axis=1)
                cut=beg+int(np.argmin(energy))*640+320
            y,chunk=chunk[:cut],chunk[cut:]
            peak=np.max(abs(y))
            if len(y)<32000 or peak<0.008 or np.std(y)<.001:
                continue
            count+=1
            y=y*(1+CFG["normalize"]*(min(6,0.93/peak)-1))
            sf.write(str(clips/f"clip_{count:04d}.wav"),y,32000)
    if count<2:
        raise ValueError("Fewer than two valid clips. Check the recording and silence threshold.")
    print("clips",count)

@lru_cache(maxsize=1)
def asr_model():
    from funasr import AutoModel
    path=next((ROOT/"tools/asr/models").glob("speech_paraformer-large*"))
    return AutoModel(model=str(path),device="cpu",ncpu=4,
                     disable_update=True,disable_pbar=True,disable_log=True)

def recognize(x):
    result=asr_model().generate(input=np.ascontiguousarray(x,dtype="float32"),batch_size=1)
    return (result[0].get("text","") if result else "").replace("|"," ").replace("\n"," ").strip()

def transcribe():
    clips=sorted(Path(CFG["clips"]).glob("*.wav"))
    labels={}
    for i,f in enumerate(clips):
        labels[f.name]=recognize(read(f,16000))
        progress(i+1,len(clips))
    (JOB/"labels.json").write_text(json.dumps(labels,ensure_ascii=False),encoding="utf8")



def phones_for(text):
    # The bundle's light Mandarin frontend avoids loading a second large G2PW session.
    from text.cleaner import clean_text
    from text.symbols2 import symbols
    phonemes,counts,norm=clean_text(text,"zh","v1")
    return [p if p in symbols else "UNK" for p in phonemes], counts, norm

def base_weights(ver):
    if ver=="v2":
        base=PRE/"gsv-v2final-pretrained"
        return base/"s2G2333k.pth",base/"s2D2333k.pth"
    if ver not in ("v2Pro","v2ProPlus"):
        raise ValueError(ver)
    return PRE/f"v2Pro/s2G{ver}.pth",PRE/f"v2Pro/s2D{ver}.pth"

def load_decoder(path):
    from module.models import SynthesizerTrn
    from process_ckpt import get_sovits_version_from_path_fast, load_sovits_new
    from utils import HParams
    _,ver,_=get_sovits_version_from_path_fast(str(path))
    if ver not in ("v1","v2","v2Pro","v2ProPlus"):
        raise ValueError(f"Unsupported {ver}. Use v2, v2Pro or v2ProPlus.")
    state=load_sovits_new(str(path))
    hp=state["config"]
    if isinstance(hp,dict):
        hp=HParams(**hp)
    hp.model.version=ver
    hp.model.semantic_frame_rate="25hz"
    net=SynthesizerTrn(hp.data.filter_length//2+1,hp.train.segment_size//hp.data.hop_length,
                       n_speakers=hp.data.n_speakers,**hp.model)
    del net.enc_q
    missing,extra=net.load_state_dict(state["weight"],strict=False)
    if missing:
        raise ValueError(f"Incompatible checkpoint {ver}: {missing[:5]}")
    return net.to(DEVICE).eval(),hp,ver

def hubert():
    from transformers import HubertConfig,HubertModel
    base=PRE/"chinese-hubert-base"
    model=HubertModel(HubertConfig.from_json_file(str(base/"config.json")))
    state=torch.load(str(base/"pytorch_model.bin"),map_location="cpu",weights_only=True)
    prefix="encoder.pos_conv_embed.conv."
    for i,old in enumerate(("weight_g","weight_v")):
        new=prefix+f"parametrizations.weight.original{i}"
        if prefix+old in state and new in model.state_dict():
            state[new]=state.pop(prefix+old)
    model.load_state_dict(state,strict=True)
    return model.to(DEVICE).eval()

def encode(model,x):
    x=torch.from_numpy(np.ascontiguousarray(x,dtype="float32")).to(DEVICE)
    x=x*(1145.14*(0.5+0.475/max(0.01,float(x.abs().max()))))
    return model(x[None])["last_hidden_state"].transpose(1,2)

@no_grad()
def features():
    import gc
    from transformers import AutoTokenizer,AutoModel
    for name in ("3-bert","4-cnhubert","5-wav32k","7-sv_cn"):
        (JOB/name).mkdir(exist_ok=True)
    labels=CFG["labels"]
    ver=CFG["version"]
    bert_path=str(PRE/"chinese-roberta-wwm-ext-large")
    tok=AutoTokenizer.from_pretrained(bert_path,local_files_only=True)
    bert=AutoModel.from_pretrained(bert_path,local_files_only=True,add_pooling_layer=False,torch_dtype=torch.float16 if DEVICE=="cuda" else torch.float32).eval()
    use_gpu=DEVICE=="cuda" and torch.cuda.mem_get_info()[0]>2400*1024**2
    if use_gpu:
        bert=bert.to(DEVICE)
    else:
        bert=bert.float()
    progress(5,100)
    text_rows=[]
    for f,line in labels.items():
        ph,counts,norm=phones_for(line)
        if not ph or not norm:
            print("Skipping unaligned clip",f)
            continue
        tensors=tok(norm,return_tensors="pt")
        if use_gpu:
            tensors=tensors.to(DEVICE)
        emb=bert.base_model(**tensors,output_hidden_states=True).hidden_states[-3][0,1:-1].float().cpu()
        if not torch.isfinite(emb).all():
            raise ValueError("Invalid BERT features")
        if len(emb)!=len(counts):
            raise ValueError(f"{f}: correct the Mandarin transcript to match the audio.")
        emb=torch.repeat_interleave(emb,torch.tensor(counts),dim=0).T.contiguous()
        torch.save(emb.half(),JOB/"3-bert"/(f+".pt"))
        text_rows.append(f"{f}\t{' '.join(ph)}\t{counts}\t{norm}")
        progress(5+19*len(text_rows)//len(labels),100)
    del bert,tok
    torch.cuda.empty_cache()
    gc.collect()
    if len(text_rows)<2:
        raise ValueError("At least two valid Mandarin clips are required.")
    (JOB/"2-name2text.txt").write_text("\n".join(text_rows)+"\n",encoding="utf8")
    progress(1,4)
    enc=hubert()
    files=[row.split("\t")[0] for row in text_rows]
    for idx,f in enumerate(files,1):
        progress(25+24*idx//len(files),100)
        x=read(Path(CFG["clips"])/f,32000)
        x=fit(x,max(32000,round(len(x)/1280)*1280))
        x=x*(0.5+0.475/max(.01,np.max(abs(x))))
        sf.write(str(JOB/"5-wav32k"/f),x,32000)
        ssl=encode(enc,resample(x,32000,16000))
        torch.save(ssl.cpu().half(),JOB/"4-cnhubert"/(f+".pt"))
    del enc
    torch.cuda.empty_cache()
    progress(2,4)
    if "Pro" in ver:
        import sv
        sv.sv_path = str(PRE / "sv" / Path(sv.sv_path).name)
        from sv import SV
        speaker=SV(DEVICE,False)
        for idx,f in enumerate(files,1):
            progress(50+24*idx//len(files),100)
            x=torch.from_numpy(read(JOB/"5-wav32k"/f,16000)).to(DEVICE)[None]
            torch.save(speaker.compute_embedding3(x).cpu(),JOB/"7-sv_cn"/(f+".pt"))
        del speaker
    progress(3,4)
    net,_,_=load_decoder(base_weights(ver)[0])
    rows=["item_name\tsemantic_audio"]
    for f in files:
        ssl=torch.load(JOB/"4-cnhubert"/(f+".pt"),map_location=DEVICE,weights_only=True).float()
        codes=net.extract_latent(ssl)[0,0].tolist()
        rows.append(f+"\t"+" ".join(map(str,codes)))
    (JOB/"6-name2semantic.tsv").write_text("\n".join(rows)+"\n",encoding="utf8")
    progress(4,4)

def resume_payload(stage):
    state=CFG.get("resume_state")
    if not state:
        return None
    data=torch.load(state,map_location="cpu",weights_only=True)
    if (data["epoch"],data["version"],data["stage"])!=(CFG["start"],CFG["version"],stage):
        raise ValueError("Wrong epoch, version or training stage in saved state.")
    print("Restoring training state",stage,data["epoch"],flush=True)
    return data


def read_weights(path):
    import io
    from utils import HParams
    # The Pro export replaces the two ZIP signature bytes with its version.
    with open(path,"rb") as f:
        header=f.read(2)
        data=io.BytesIO(b"PK"+f.read()) if header in (b"05",b"06") else path
    with torch.serialization.safe_globals([HParams]):
        return torch.load(data,map_location="cpu",weights_only=True)["weight"]


def publish_epoch(stage,epoch,file,make_state):
    if not CFG.get("destination"):
        return
    dest=Path(CFG["destination"])
    name=dest.name
    target=dest/("sovits" if stage=="s2" else "GPT")/file.name.replace("voice",name,1)
    state=dest/"training_state"/f"{stage}_e{epoch}.pt"
    def install(path,write):
        import tempfile
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        with tempfile.TemporaryDirectory(prefix=".writing-",dir=path.parent) as tmp:
            part=Path(tmp)/"snapshot.tmp"
            write(part)
            if os.name=="nt":
                part.rename(path)
            else:
                os.link(part,path)
    if CFG["save_state"]:
        data=make_state()
        data.update(version=CFG["version"],stage=stage,epoch=epoch,
                    cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state())
        install(state,lambda part:torch.save(data,part))
    import shutil
    install(target,lambda part:shutil.copyfile(file,part))
    file.unlink()
    print("Saved",target,flush=True)


def restore_rng(data):
    torch.set_rng_state(data["cpu_rng"])
    torch.cuda.set_rng_state(data["gpu_rng"])


def train_s2():
    import logging
    ver=CFG["version"]
    if DEVICE!="cuda":
        raise RuntimeError("Training requires NVIDIA CUDA.")
    src=Path(CFG["features"])
    path=TARGET/"configs"/("s2.json" if ver=="v2" else f"s2{ver}.json")
    cfg=json.loads(path.read_text(encoding="utf8"))
    cfg.update(version=ver,name="voice",s2_ckpt_dir=str(JOB),save_weight_dir=str(JOB))
    cfg["data"]["exp_dir"]=str(src)
    cfg["model"]["version"]=ver
    # Shorter adversarial windows reduce peak VRAM on 8 GB cards.
    if torch.cuda.get_device_properties(0).total_memory <= 9*1024**3:
        cfg["train"]["segment_size"]=10240
    start=CFG.get("start",0)
    epochs=start+CFG["epochs"]
    g,d=base_weights(ver)
    cfg["train"].update(epochs=epochs,batch_size=CFG["batch"],learning_rate=CFG["lr"],
                        text_low_lr_rate=CFG["text_lr"],gpu_numbers="0",fp16_run=CFG["half"],
                        pretrained_s2G=str(g),pretrained_s2D=str(d),save_every_epoch=epochs+1,
                        if_save_latest=True,if_save_every_weights=True,grad_ckpt=False)
    conf=JOB/"train_s2.json"
    conf.write_text(json.dumps(cfg),encoding="utf8")
    sys.argv=[str(TARGET/"s2_train.py"),"--config",str(conf)]
    # This CLI job only needs load_audio. Avoid importing the entire Gradio web UI.
    import types
    audio_io=types.ModuleType("tools.my_utils")
    audio_io.load_audio=lambda file,sr:read(file,sr)
    sys.modules["tools.my_utils"]=audio_io
    import s2_train as t
    h=t.hps
    torch.manual_seed(h.train.seed)
    # Training progress is shown in ComfyUI, skip rendering matplotlib previews.
    t.utils.plot_spectrogram_to_numpy=lambda *_:np.zeros((1,1,3),dtype=np.uint8)
    ds=t.TextAudioSpeakerLoader(h.data,version=ver)
    sampler=t.DistributedBucketSampler(ds,h.train.batch_size,[32,300,450,650,950,1500],num_replicas=1,rank=0)
    # Small datasets are repeated internally. Reuse immutable CPU samples.
    class Repeated(torch.utils.data.Dataset):
        def __len__(self):
            return len(ds)
        @lru_cache(maxsize=16)
        def fetch(self,key):
            return ds.get_audio_text_speaker_pair([key[0],list(key[1])])
        def __getitem__(self,index):
            name,phones=ds.audiopaths_sid_text[index]
            return self.fetch((name,tuple(phones)))
    loader=t.DataLoader(Repeated(),num_workers=0,batch_sampler=sampler,collate_fn=t.TextAudioSpeakerCollate(version=ver))
    if not len(loader):
        raise ValueError("No valid batches. Check clip lengths and phonemes.")
    gen=t.SynthesizerTrn(h.data.filter_length//2+1,h.train.segment_size//h.data.hop_length,
                         n_speakers=h.data.n_speakers,**h.model)
    class TrainingDiscriminator(t.MultiPeriodDiscriminator):
        def forward(self,real,prediction):
            # Only the generator needs gradients on the second discriminator pass.
            if prediction.requires_grad:
                self.zero_grad(set_to_none=True)
                self.requires_grad_(False)
                try:
                    return super().forward(real,prediction)
                finally:
                    self.requires_grad_(True)
            return super().forward(real,prediction)
    disc=TrainingDiscriminator(h.model.use_spectral_norm,version=ver)
    for model,file in [(gen,g),(disc,d)]:
        state=torch.load(str(file),map_location="cpu",weights_only=False)["weight"]
        print(file,model.load_state_dict(state,strict=False))
        model.cuda()
    del state
    restored=resume_payload("s2")
    if restored:
        gen.load_state_dict(restored["generator"])
        disc.load_state_dict(restored["discriminator"])
    elif CFG.get("initial"):
        missing,extra=gen.load_state_dict(read_weights(CFG["initial"]),strict=False)
        if extra or any(not k.startswith("enc_q.") for k in missing):
            raise RuntimeError("The selected SoVITS weights do not match this architecture.")
        print("Loaded exported SoVITS weights",CFG["initial"])
    small=list(gen.enc_p.text_embedding.parameters())+list(gen.enc_p.encoder_text.parameters())+list(gen.enc_p.mrte.parameters())
    ids={id(p) for p in small}
    groups=[{"params":[p for p in gen.parameters() if p.requires_grad and id(p) not in ids]},
            {"params":small,"lr":h.train.learning_rate*h.train.text_low_lr_rate}]
    opts=[torch.optim.AdamW(p,fused=True,lr=h.train.learning_rate,betas=h.train.betas,eps=h.train.eps)
          for p in [groups,disc.parameters()]]
    sched=[torch.optim.lr_scheduler.ExponentialLR(o,gamma=h.train.lr_decay) for o in opts]
    scaler=t.GradScaler(enabled=h.train.fp16_run)
    if restored:
        for obj,data in zip(opts,restored["optimizers"]):
            obj.load_state_dict(data)
        for obj,data in zip(sched,restored["schedulers"]):
            obj.load_state_dict(data)
        if restored["scaler"] and scaler.is_enabled():
            scaler.load_state_dict(restored["scaler"])
        t.global_step=restored["step"]
        restore_rng(restored)
        del restored, data
    elif start:
        t.global_step=CFG.get("previous_steps") or start*len(loader)
        for lr in sched:
            lr.last_epoch=start
            for group in lr.optimizer.param_groups:
                group["lr"]*=h.train.lr_decay**start
    start_step=t.global_step
    def training_state():
        return dict(generator=gen.state_dict(),discriminator=disc.state_dict(),
                    optimizers=[opt.state_dict() for opt in opts],
                    schedulers=[s.state_dict() for s in sched],scaler=scaler.state_dict(),step=t.global_step)
    log=logging.getLogger("GSV")
    log.setLevel(logging.INFO)
    log.addHandler(logging.StreamHandler())
    writer=t.SummaryWriter(str(JOB/"events"))
    def report_step(opt,args,kwargs):
        if t.global_step%5==0:
            progress(t.global_step-start_step,CFG["epochs"]*len(loader))
    opts[0].register_step_post_hook(report_step)
    opts[0].register_step_post_hook(lambda opt,*_: opt.zero_grad(set_to_none=True))
    for epoch in range(start+1,epochs+1):
        t.train_and_evaluate(0,epoch,h,[gen,disc],opts,sched,scaler,[loader,None],log,[writer,None])
        for lr in sched:
            lr.step()
        if epoch==epochs or (CFG["save_every"] and (epoch-start)%CFG["save_every"]==0):
            if not all(torch.isfinite(p).all() for p in gen.parameters()):
                raise ValueError("Non-finite SoVITS parameters. Lower the learning rate.")
            os.chdir(JOB)
            result=t.savee(gen.state_dict(),f"voice_e{epoch}_s{t.global_step}",epoch,t.global_step,h,
                           model_version=ver if "Pro" in ver else None)
            if result!="Success.":
                raise RuntimeError(result)
            publish_epoch("s2",epoch,JOB/f"voice_e{epoch}_s{t.global_step}.pth",training_state)
        progress(epoch-start,CFG["epochs"])
    writer.close()

def train_s1():
    from AR.data.dataset import Text2SemanticDataset
    from AR.models.t2s_lightning_module import Text2SemanticLightningModule
    from pytorch_lightning import Trainer,seed_everything,Callback
    import yaml
    src=Path(CFG["features"])
    cfg=yaml.safe_load((TARGET/"configs/s1longer-v2.yaml").read_text(encoding="utf8"))
    cfg["pretrained_s1"]=str(next((PRE/"gsv-v2final-pretrained").glob("s1*.ckpt")))
    start=CFG.get("start",0)
    cfg["train"].update(batch_size=CFG["batch"],epochs=start+CFG["epochs"],if_dpo=CFG["dpo"])
    cfg["data"]["num_workers"]=0
    seed_everything(cfg["train"]["seed"])
    ds=Text2SemanticDataset(str(src/"2-name2text.txt"),str(src/"6-name2semantic.tsv"))
    loader=torch.utils.data.DataLoader(ds,batch_size=CFG["batch"],shuffle=True,collate_fn=ds.collate,num_workers=0)
    net=Text2SemanticLightningModule(cfg,JOB)
    restored=resume_payload("s1")
    if restored:
        net.load_state_dict(restored.pop("model"))
    elif CFG.get("initial"):
        net.load_state_dict(read_weights(CFG["initial"]))
        print("Loaded exported GPT weights",CFG["initial"])
    class Export(Callback):
        def on_train_start(self,trainer,pl_module):
            if not restored:
                return
            trainer.optimizers[0].load_state_dict(restored["optimizer"])
            pl_module.lr_schedulers().load_state_dict(restored["scheduler"])
            scaler=getattr(trainer.precision_plugin,"scaler",None)
            if scaler and restored["scaler"]:
                scaler.load_state_dict(restored["scaler"])
            for n,p in pl_module.named_parameters():
                if n in restored["grads"]:
                    p.grad=restored["grads"][n].to(p.device)
            restore_rng(restored)
            restored.clear()
        def capture(self,trainer,model):
            scaler=getattr(trainer.precision_plugin,"scaler",None)
            return dict(model=model.state_dict(),optimizer=trainer.optimizers[0].state_dict(),
                        scheduler=model.lr_schedulers().state_dict(),scaler=scaler.state_dict() if scaler else {},
                        grads={k:v.grad.detach() for k,v in model.named_parameters() if v.grad is not None})

        def on_train_batch_end(self,trainer,pl_module,outputs,batch,batch_idx):
            if batch_idx%5==0:
                progress(trainer.current_epoch*len(loader)+batch_idx,CFG["epochs"]*len(loader))
        def on_train_epoch_end(self,trainer,pl_module):
            local=trainer.current_epoch+1
            epoch=start+local
            if local==CFG["epochs"] or (CFG["save_every"] and local%CFG["save_every"]==0):
                if not trainer.global_step:
                    raise RuntimeError("No optimizer steps completed. Reduce batch size.")
                weights={k:v.detach().cpu().half() for k,v in pl_module.state_dict().items()}
                if not all(torch.isfinite(v).all() for v in weights.values()):
                    raise ValueError("Non-finite GPT weights.")
                torch.save(dict(weight=weights,config=cfg,info=f"GPT-e{epoch}"),JOB/f"voice-e{epoch}.ckpt")
                publish_epoch("s1",epoch,JOB/f"voice-e{epoch}.ckpt",lambda:self.capture(trainer,pl_module))
            progress(local,CFG["epochs"])
    trainer=Trainer(accelerator="gpu",devices=1,max_epochs=CFG["epochs"],logger=False,
                    enable_checkpointing=False,default_root_dir=str(JOB),callbacks=[Export()],
                    precision="16-mixed" if CFG["half"] else "32-true",
                    num_sanity_val_steps=0,limit_val_batches=0,enable_progress_bar=False)
    trainer.fit(net,train_dataloaders=loader)



def track_pitch(x,y,rate,amount,semitones):
    if amount==0 and semitones==0:
        return y
    import parselmouth as pm
    from parselmouth.praat import call

    dst=pm.Sound(y,sampling_frequency=rate)
    d=dst.to_pitch(time_step=.01,pitch_floor=65,pitch_ceiling=1000)
    g=d.selected_array["frequency"]
    voiced=g>0
    if not np.any(voiced):
        return y
    shift=np.zeros_like(g)
    if amount:
        src=pm.Sound(x,sampling_frequency=rate)
        s=src.to_pitch(time_step=.01,pitch_floor=65,pitch_ceiling=1000)
        # Both signals have the same sample grid. Never interpolate Hz through
        # zero or median-filter across unrelated voiced segments.
        f=s.selected_array["frequency"]
        valid=voiced & (f>0) & (s.selected_array["strength"]>.5) & (d.selected_array["strength"]>.5)
        indices=np.flatnonzero(valid)
        if len(indices)>0:
            delta=12*np.log2(f[valid]/g[valid])
            grid=np.arange(len(g))
            delta=np.interp(grid,indices,delta)
            filtered=median_filter(delta,size=3,mode="nearest")
            delta=np.where(np.abs(delta-filtered)>1.2,filtered,delta)
            # Bridge short tracking dropouts, but don't drag a note across a breath.
            reliable=maximum_filter1d(valid,size=7)
            shift=np.clip(delta,-16,16)*reliable*amount
    shift+=semitones
    if not np.any(np.abs(shift[voiced])>.01):
        return y
    times=d.xs()
    pitch=np.clip(g[voiced]*2**(shift[voiced]/12),50,1250)
    manip=call(dst,"To Manipulation",0.01,65,1000)
    tier=call("Create PitchTier","melody",0,len(y)/rate)
    for t,p in zip(times[voiced],pitch):
        call(tier,"Add point",float(t),float(p))
    call([tier,manip],"Replace pitch tier")
    audio=call(manip,"Get resynthesis (overlap-add)").values[0]
    return fit(audio.astype("float32"),len(y))


def align_energy(x,y,sr,gate):
    hop=sr//100
    presence=butter(2,[2650,5450],btype="bandpass",fs=sr,output="sos")
    highs=butter(2,6500,btype="highpass",fs=sr,output="sos")

    def rms(a):
        power=uniform_filter1d(a.astype("float64")**2,int(sr*.07))[::hop]
        return np.sqrt(np.maximum(power,0))

    # Use the source only as an envelope, never as a second voice. Correct
    # missing presence and excess hiss independently, with bounded gains.
    out=np.empty_like(y)
    stride=10*sr
    pad=sr//4
    for start in range(0,len(y),stride):
        end=min(start+stride,len(y))
        left=max(start-pad,0)
        right=min(end+pad,len(y))
        src=x[left:right]
        dst=y[left:right]
        orig,gen=rms(src),rms(dst)
        scale=np.clip(orig/(gen+1e-5),0,4)*np.clip(orig/10**(gate/20),0,1)
        grid=np.arange(len(scale))*hop
        idx=np.arange(start-left,end-left)
        block=y[start:end].copy()
        for sos,lo,hi in ((presence,0,.65),(highs,-.32,0)):
            band=sosfiltfilt(sos,dst)
            target=rms(sosfiltfilt(sos,src))/(orig+1e-5)
            current=rms(band)/(gen+1e-5)
            relative=(target+.025)/(current+.025)
            gain=gaussian_filter1d(np.clip(relative**.65-1,lo,hi),3)
            block+=band[start-left:end-left]*np.interp(idx,grid,gain)
        out[start:end]=block*np.interp(idx,grid,gaussian_filter1d(scale,1.5))
    peak=np.max(np.abs(out))
    if peak>.99:
        out*=.99/peak
    return out


@no_grad()
def convert():
    progress(4,100)
    print("Device:",DEVICE, "ASR:",CFG["asr"])
    import gc
    import faulthandler
    faulthandler.dump_traceback_later(60,repeat=False)
    from text import cleaned_text_to_sequence
    torch.manual_seed(CFG["seed"])
    sr=32000
    x=read(CFG["audio"],sr)
    ref=read(CFG["ref"],sr)
    pos=int(CFG["ref_start"]*sr)
    ref=ref[pos:pos+int(CFG["ref_len"]*sr)]
    if len(ref)<sr or np.std(ref)<.001:
        raise ValueError("Reference too short or silent. Check its start time.")
    ref=ref*(0.9/max(np.abs(ref)))
    if len(x)<sr//2 or np.std(x)<.0001:
        raise ValueError("Source too short or silent. Check vocal separation.")
    parts=math.ceil(len(x)/(CFG["chunk"]*sr))
    step=1280
    bounds=[round(i*len(x)/parts/step)*step for i in range(parts)]+[len(x)]
    margin=step*6
    spans=[(max(0,l-margin),min(len(x),r+margin)) for l,r in zip(bounds,bounds[1:])]
    texts=[""]*parts
    progress(6,100)
    if CFG["asr"]:
        print("Loading local Paraformer")
        for i,(l,r) in enumerate(spans):
            if np.std(x[l:r])>.002:
                texts[i]=recognize(resample(x[l:r],sr,16000))
            progress(6+int(30*(i+1)/parts),100)
        asr_model.cache_clear()
        gc.collect()
    offset=36 if CFG["asr"] else 6
    progress(offset+2,100)
    print("Loading SoVITS")
    net,hp,ver=load_decoder(CFG["weight"])
    if hp.data.sampling_rate!=sr:
        raise ValueError("Only 32 kHz SoVITS decoders are supported.")
    wav=torch.from_numpy(ref).to(DEVICE)[None]
    # Compute only the reference STFT. Avoid importing the unused mel filters and compiling Numba kernels.
    n,hop,win=hp.data.filter_length,hp.data.hop_length,hp.data.win_length
    pad=(n-hop)//2
    padded=torch.nn.functional.pad(wav,(pad,pad),mode="reflect")
    stft=torch.stft(padded,n,hop,win,torch.hann_window(win,device=DEVICE),center=False,return_complex=True)
    spec=(stft.real.square()+stft.imag.square()+1e-8).sqrt()
    speaker=None
    if "Pro" in ver:
        import sv
        sv.sv_path = str(PRE / "sv" / Path(sv.sv_path).name)
        from sv import SV
        speaker=SV(DEVICE,False).compute_embedding3(torch.from_numpy(resample(ref,sr,16000)).to(DEVICE)[None])
    progress(offset+7,100)
    print("Loading HuBERT")
    enc=hubert()
    progress(offset+13,100)
    summed=np.zeros_like(x)
    weights=np.zeros_like(x)
    for i,(l,r) in enumerate(spans):
        y=x[l:r]
        if np.std(y)<.00035:
            progress(offset+13+int((75-offset)*(i+1)/parts),100)
            continue
        ph=phones_for(texts[i])[0] if texts[i] else []
        ids=cleaned_text_to_sequence(ph or [","],"v1" if ver=="v1" else "v2")
        text=torch.tensor([ids],device=DEVICE,dtype=torch.long)
        # One 25 Hz code emits 1280 samples. Account for the HuBERT convolutional receptive field.
        frames=math.ceil(len(y)/step)
        wave16=fit(resample(y,sr,16000),frames*640+160)
        with torch.autocast(device_type=DEVICE,dtype=torch.float16,enabled=DEVICE=="cuda"):
            features16=encode(enc,wave16)
        if not torch.isfinite(features16).all():
            features16=encode(enc,wave16)
        code=net.extract_latent(features16.float())
        audio=net.decode(code,text,spec,noise_scale=CFG["noise"],sv_emb=speaker)[0,0].float().cpu().numpy()
        if abs(len(audio)-len(y))>step*2:
            raise RuntimeError(f"Chunk {i+1} timing mismatch: {len(y)} / {len(audio)}")
        audio=fit(audio,len(y))
        w=np.ones_like(y)
        if i:
            w[:2*margin]=np.linspace(0,1,2*margin)
        if i+1<parts:
            w[-2*margin:]=np.linspace(1,0,2*margin)
        summed[l:r]+=w*audio
        weights[l:r]+=w
        progress(offset+13+int((75-offset)*(i+1)/parts),100)
    y=summed/np.maximum(weights,1e-6)
    write("decoded.wav",y,sr)
    del net,enc
    finish_vocals(x,y,sr)
    faulthandler.cancel_dump_traceback_later()

def retune():
    progress(10,100)
    finish_vocals(read(CFG["audio"],32000),read(CFG["decoded"],32000),32000)

def finish_vocals(x,y,sr):
    print("Pitch correction")
    y=track_pitch(x,y,sr,CFG["pitch"],CFG["semitones"])
    progress(96,100)
    y=align_energy(x,y,sr,CFG["gate"])
    if np.std(y)<1e-5:
        raise ValueError("No usable vocals generated.")
    write("converted.wav",y,sr)
    progress(100,100)
def speak():
    progress(5,100)
    import sv
    sv.sv_path=str(PRE/'sv'/Path(sv.sv_path).name)
    os.environ["bert_path"]=str(PRE/"chinese-roberta-wwm-ext-large")
    from process_ckpt import get_sovits_version_from_path_fast
    _,version,_=get_sovits_version_from_path_fast(CFG['sovits'])
    if version not in ('v2','v2Pro','v2ProPlus'):
        raise ValueError("Select v2, v2Pro or v2ProPlus weights.")
    # Match training pronunciation and avoid loading a second large ONNX model.
    from text import chinese
    sys.modules["text.chinese2"]=chinese
    import faulthandler
    faulthandler.dump_traceback_later(35,repeat=False)
    from TTS_infer_pack.TTS import TTS,TTS_Config
    config=TTS_Config({'custom':dict(device=DEVICE,is_half=DEVICE=='cuda',version=version,
        t2s_weights_path=CFG['gpt'],vits_weights_path=CFG['sovits'],
        cnhuhbert_base_path=str(PRE/'chinese-hubert-base'),bert_base_path=os.environ['bert_path'])})
    config.configs_path=str(JOB/'tts_infer.yaml')
    progress(20,100)
    engine=TTS(config)
    progress(50,100)
    lang={'Chinese':'all_zh','English':'en','Japanese':'all_ja','Auto':'auto','Chinese + English':'zh'}
    params=dict(text=CFG['text'],text_lang=lang[CFG['language']],ref_audio_path=CFG['ref'],
        prompt_text=CFG['prompt'],prompt_lang=lang[CFG['ref_language']],seed=CFG['seed'],
        speed_factor=CFG['speed'],top_k=CFG['top_k'],top_p=CFG['top_p'],temperature=CFG['temperature'],
        fragment_interval=CFG['pause'],text_split_method='cut5',batch_size=1,split_bucket=False,
        return_fragment=False,parallel_infer=True)
    result=list(engine.run(params))
    if not result or any(sr!=result[0][0] for sr,_ in result):
        raise RuntimeError("Speech inference returned no consistent audio.")
    audio=np.concatenate([samples.reshape(-1) for _,samples in result])
    if audio.dtype==np.int16:audio=audio.astype('float32')/32768.
    if not len(audio) or np.std(audio)<1e-5:raise RuntimeError("Silent speech. Check the text and reference clip.")
    write("speech.wav",audio,result[0][0])
    faulthandler.cancel_dump_traceback_later()
    progress(100,100)


if __name__=="__main__":
    {"speech":speak,"retune":retune,"split":split,"slice":slice_audio,"asr":transcribe,"features":features,"s2":train_s2,"s1":train_s1,"convert":convert}[REQUEST.stem]()
    # All files have been closed and the trainer returned successfully. Avoid
    # Windows CUDA DLL finalizers crashing the isolated process on shutdown.
    if os.name=="nt" and REQUEST.stem in ("s1","s2") and CFG.get("destination"):
        torch.cuda.synchronize()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
