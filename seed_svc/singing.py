"""Isolated 44.1 kHz singing worker. Adapted from Plachtaa/seed-vc inference.py."""
import sys, os, time, math, json
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
import numpy as np
import torch
import torchaudio
import soundfile as sf
import yaml
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import resample_poly
from transformers import WhisperFeatureExtractor, WhisperModel
from modules.audio import mel_spectrogram
from modules.bigvgan import bigvgan
from modules.campplus.DTDNN import CAMPPlus
from modules.commons import build_model, recursive_munch
from modules.rmvpe import RMVPE

RATE, HOP = 44100, 512

def read(path):
    with sf.SoundFile(str(path)) as f:
        rate=f.samplerate
        divisor=math.gcd(RATE,rate)
        up,down=RATE//divisor,rate//divisor
        # Limit integer index products in older Windows SciPy builds.
        block=max(1,min(1048576,(1<<29)//up)//down)*down
        parts=[]
        for start in range(0,len(f),block):
            a=max(0,start-32*down)
            f.seek(a)
            x=f.read(start-a+block+32*down,dtype='float32',always_2d=True).mean(1)
            if up!=down:
                x=resample_poly(x,up,down)
            left=(start-a)//down*up
            parts.append(x[left:left+block//down*up])
        return np.concatenate(parts) if parts else np.zeros(0,dtype='float32')

def load_models(root,device):
    config = root / "Seed-VC/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"
    checkpoint = root / "Seed-VC/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"
    params = yaml.safe_load(config.read_text(encoding="utf-8"))["model_params"]
    model = build_model(recursive_munch(params), stage="DiT")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["net"]
    for name, layer in model.items():
        values = {k.removeprefix("module."): v for k, v in weights[name].items()}
        # Recreate deterministic positional indices from the local model, never skip trained parameters.
        values.pop("estimator.input_pos",None)
        missing, extra = layer.load_state_dict(values, strict=False)
        print(name,"missing",missing[:10],"unused",len(extra),extra[:5],flush=True)
        bad = [n for n in missing if n.split(".")[-1] not in ("input_pos", "freqs")]
        if bad:
            raise ValueError(f"Incompatible Seed-VC checkpoint ({name}): {bad[:5]}")
        layer.eval().to(device)
    del weights, values
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=3072)
    speaker = CAMPPlus(feat_dim=80, embedding_size=192)
    speaker.load_state_dict(torch.load(root / "campplus/campplus_cn_common.bin",
                                       map_location="cpu", weights_only=True))
    speaker.eval().to(device)
    f0 = RMVPE(str(root / "VoiceConversionWebUI/rmvpe.pt"), is_half=False, device=device)
    return model, speaker, f0

def vocoder(root, device):
    folder = root / "bigvgan_v2_44khz_128band_512x"
    config = bigvgan.load_hparams_from_json(str(folder / "config.json"))
    gen = bigvgan.BigVGAN(config, use_cuda_kernel=False)
    weights = torch.load(folder / "bigvgan_generator.pt", map_location="cpu", weights_only=True)["generator"]
    if any(k.endswith("weight_g") for k in weights):
        gen.load_state_dict(weights)
        gen.remove_weight_norm()
    else:
        gen.remove_weight_norm()
        gen.load_state_dict(weights)
    return gen.eval().to(device)

def level(x):
    return x * min(5.0, .9 / max(np.max(np.abs(x)), 1e-5))

def sections(signal, seconds):
    frames = len(signal) // HOP
    energy = uniform_filter1d(np.mean(signal.reshape(-1, HOP) ** 2, axis=1), 6)
    size = int(seconds * RATE / HOP)
    left = 0
    while frames - left > size:
        high = min(left + size, frames - 90)
        low = max(left + 100, high - 105)
        cut = low + int(np.argmin(energy[low:high]))
        yield left, cut
        left = cut
    yield left, frames

def dynamics(src, generated, gate):
    hop = RATE // 100
    def envelope(wave):
        power = uniform_filter1d(wave.astype(np.float64) ** 2, int(.09 * RATE))[::hop]
        return np.sqrt(np.maximum(0, power))
    x, y = envelope(src), envelope(generated)
    gain = np.clip(x / np.maximum(y, .0002), 0, 4)
    gain *= np.clip(x / 10 ** (gate / 20), 0, 1)
    gain = gaussian_filter1d(gain, 2)
    grid = np.arange(len(gain)) * hop
    for start in range(0, len(src), RATE * 10):
        stop = min(start + RATE * 10, len(src))
        generated[start:stop] *= np.interp(np.arange(start, stop), grid, gain)
    generated *= min(1., .98 / max(float(np.abs(generated).max()), 1e-6))
    return generated

@torch.no_grad()
def sing(cfg, root, job):
    started=time.monotonic()
    def progress(n):
        (job/'progress').write_text(f'{n} 100',encoding='ascii')
        print(f'[Seed-VC +{time.monotonic()-started:.1f}s] {n}%',flush=True)
    progress(2)
    manifest=json.loads((HERE/'weights.json').read_text(encoding='utf8'))
    for name,entry in manifest.items():
        path=root/name
        if not path.is_file() or path.stat().st_size!=entry['bytes']:
            raise FileNotFoundError(f'Model missing or incomplete: {path}. Run Install.cmd to repair.')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_half=device.type=='cuda'
    torch.manual_seed(cfg['seed'])
    src=read(cfg['audio'])
    ref=read(cfg['ref'])
    start=int(cfg['ref_start']*RATE)
    ref=ref[start:start+int(min(15,cfg['ref_len'])*RATE)]
    if len(ref)<RATE or not np.isfinite(ref).all() or np.std(ref)<.001:
        raise ValueError('Reference too short or silent. Use 4-10 seconds of clean solo voice.')
    if len(src)<RATE//2 or not np.isfinite(src).all() or np.std(src)<.0001:
        raise ValueError('Source vocal is too short or silent.')
    steps=int(cfg.get('diffusion_steps',32))
    print(f"Seed-VC 44.1 kHz | {device} | RMVPE | {steps} steps | {cfg['semitones']:+g} st | {len(ref)/RATE:.2f}s ref",flush=True)
    model,speaker,pitch=load_models(root,device)
    progress(14)
    whisper=str(root/'whisper-small')
    encoder=WhisperModel.from_pretrained(whisper,local_files_only=True,use_safetensors=True,
              torch_dtype=torch.float16 if use_half else torch.float32).encoder.eval().to(device)
    extractor=WhisperFeatureExtractor.from_pretrained(whisper,local_files_only=True)
    progress(20)
    gen=vocoder(root,device)
    progress(28)
    def condition(wav, frames, shift):
        audio16=torchaudio.functional.resample(wav,RATE,16000)
        batch=extractor(audio16[0].cpu().numpy(),sampling_rate=16000,return_tensors='pt')
        hidden=encoder(batch.input_features.to(device,encoder.dtype)).last_hidden_state
        semantic=hidden[:,:audio16.shape[-1]//320+1].float()
        hz=pitch.infer_from_audio(audio16[0],thred=.03)
        f0=torch.as_tensor(hz,device=device,dtype=torch.float32)[None]
        if shift:
            f0*=2**(shift/12)
        length=torch.tensor([frames],device=device)
        return model.length_regulator(semantic,ylens=length,n_quantizers=3,f0=f0)[0],audio16

    reference=torch.from_numpy(level(ref)).to(device)[None]
    mel=mel_spectrogram(reference,2048,128,RATE,HOP,2048,0,None,center=False)
    prompt,ref16=condition(reference,mel.size(-1),0)
    features=torchaudio.compliance.kaldi.fbank(ref16,num_mel_bins=80,dither=0,sample_frequency=16000)
    style=speaker((features-features.mean(0,keepdim=True))[None])
    progress(32)
    padded=np.pad(src,(0,-len(src)%HOP))
    output=np.zeros_like(padded)
    seconds=min(max(4,cfg['chunk']),28-math.ceil(len(ref)/RATE))
    spans=list(sections(padded,seconds))
    margin,overlap=32,6
    fade=.5-.5*np.cos(np.linspace(0,np.pi,2*overlap*HOP))
    for i,(start,end) in enumerate(spans):
        left=max(0,start-margin)
        right=min(len(padded)//HOP,end+margin)
        part=padded[left*HOP:right*HOP]
        if np.std(part)>.00015:
            data=torch.from_numpy(level(part)).to(device)[None]
            content,_=condition(data,right-left,cfg['semitones'])
            inputs=torch.cat((prompt,content),1)
            lengths=torch.tensor([inputs.size(1)],device=device)
            # Avoid holding the progress bar at the same value through a long segment.
            def report(step, total):
                if step % 4==0 or step==total:
                    progress(32+int(66*(i+.84*step/total)/len(spans)))
            model.cfm.step_callback=report
            with torch.autocast(device.type,dtype=torch.float16,enabled=use_half):
                pred=model.cfm.inference(inputs,lengths,mel,style,None,steps,
                                         inference_cfg_rate=.7)[:,:,mel.size(-1):]
            if not torch.isfinite(pred).all():
                raise RuntimeError('Invalid mel features.')
            # Run BigVGAN in full precision even on CUDA.
            samples=gen(pred.float())[0,0]
            if not torch.isfinite(samples).all() or samples.numel()!=len(part):
                raise RuntimeError('Invalid BigVGAN output or duration.')
            lo=(start-overlap if i else start)*HOP
            hi=(end+overlap if i+1<len(spans) else end)*HOP
            segment=samples[lo-left*HOP:hi-left*HOP].cpu().numpy().copy()
            if i:
                segment[:len(fade)]*=fade
            if i+1<len(spans):
                segment[-len(fade):]*=1-fade
            output[lo:hi]+=segment
        progress(32+int(66*(i+1)/len(spans)))
    result=dynamics(src,output[:len(src)],cfg['gate'])
    if not np.isfinite(result).all() or np.std(result)<.00001:
        raise RuntimeError('Invalid or silent output. Check reference and gate_db.')
    sf.write(str(job/'converted.wav'),result,RATE,subtype='FLOAT')
    progress(100)

if __name__=='__main__':
    torch.set_num_threads(min(6,os.cpu_count() or 2))
    request=Path(sys.argv[2]).resolve()
    root=Path(os.environ.get('SEED_VC_HOME') or Path(os.environ['GSV_PRETRAINED_DIR'])/'Seed-VC-44k')
    sing(json.loads(request.read_text(encoding='utf-8-sig')),root,request.parent)
