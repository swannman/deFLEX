#!/usr/bin/env python3
# LoRA fine-tune Whisper-medium.en in MLX (Apple Silicon) for ERASURE robustness on AMBE-vocoded
# dispatch audio. Trains on (dropout-degraded vocoded audio, ground-truth transcript) pairs from
# p25_vocode_dataset.py. Injects low-rank adapters into the decoder self+cross attention query/value
# (base frozen), teacher-forced cross-entropy on the text+eot tokens. Saves LoRA weights -> merge +
# convert to CTranslate2 for p340's faster-whisper, or run in MLX on the Mac.
#   /tmp/whisper-venv/bin/python train_lora_mlx.py <manifest.jsonl> <out.npz> [epochs] [lr] [rank]
import sys, os, json, math, time, random
import numpy as np, soundfile as sf
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx_whisper.load_models import load_model
from mlx_whisper.audio import log_mel_spectrogram, pad_or_trim, N_SAMPLES, N_FRAMES
from mlx_whisper.tokenizer import get_tokenizer

REPO="mlx-community/whisper-medium.en-mlx"

class LoRALinear(nn.Module):
    @staticmethod
    def from_linear(lin, r, alpha):
        out_d, in_d = lin.weight.shape
        l=LoRALinear(in_d,out_d,r,alpha); l.linear=lin; return l
    def __init__(self, in_d, out_d, r, alpha):
        super().__init__()
        self.scale=alpha/r; sc=1.0/math.sqrt(in_d)
        self.lora_a=mx.random.uniform(-sc,sc,(in_d,r)); self.lora_b=mx.zeros((r,out_d))
    def __call__(self,x):
        return self.linear(x) + self.scale*((x@self.lora_a)@self.lora_b)

def inject(model, r, alpha):
    n=0
    for blk in model.decoder.blocks:
        for attn in (blk.attn, blk.cross_attn):
            if attn is None: continue
            attn.query=LoRALinear.from_linear(attn.query,r,alpha)
            attn.value=LoRALinear.from_linear(attn.value,r,alpha); n+=2
    return n

def lora_params(model):
    p={}
    for i,blk in enumerate(model.decoder.blocks):
        for an,attn in (("attn",blk.attn),("cross",blk.cross_attn)):
            if attn is None: continue
            for pn in ("query","value"):
                m=getattr(attn,pn)
                p["d%d.%s.%s.a"%(i,an,pn)]=m.lora_a; p["d%d.%s.%s.b"%(i,an,pn)]=m.lora_b
    return p

def main():
    man=sys.argv[1]; out=sys.argv[2]
    EP=int(sys.argv[3]) if len(sys.argv)>3 else 2
    LR=float(sys.argv[4]) if len(sys.argv)>4 else 1e-4
    R=int(sys.argv[5]) if len(sys.argv)>5 else 8
    model=load_model(REPO, dtype=mx.float32)
    nl=model.dims.n_text_layer; nmels=model.dims.n_mels
    tok=get_tokenizer(model.is_multilingual, num_languages=getattr(model,"num_languages",99), language="en", task="transcribe")
    prefix=list(tok.sot_sequence_including_notimestamps); eot=tok.eot
    model.freeze(); ninj=inject(model,R,16)
    print("loaded %s: %d decoder layers, %d mels; injected %d LoRA adapters (r=%d)"%(REPO,nl,nmels,ninj,R),flush=True)
    items=[json.loads(l) for l in open(man)]; print("train clips:",len(items),flush=True)

    def loss_fn(model, mel, dec_in, labels, lmask):
        logits=model(mel, dec_in)
        ce=nn.losses.cross_entropy(logits, labels, reduction="none")
        return (ce*lmask).sum()/mx.maximum(lmask.sum(),1.0)
    lag=nn.value_and_grad(model, loss_fn)
    opt=optim.AdamW(learning_rate=LR)
    CKPT=int(os.environ.get("CKPT_EVERY","3000"))   # crash-safety for long unattended runs
    def save(path):
        np.savez(path, **{k:np.array(v) for k,v in lora_params(model).items()})
    t0=time.time(); step=0; run=0.0
    for ep in range(EP):
        random.shuffle(items)
        for it in items:
            try:
                a,_=sf.read(it["audio"],dtype="float32")
            except Exception: continue
            mel=pad_or_trim(log_mel_spectrogram(mx.array(a),n_mels=nmels,padding=N_SAMPLES),N_FRAMES,axis=-2)[None].astype(mx.float32)
            t=prefix+tok.encode(it["text"])+[eot]
            if len(t)<len(prefix)+2 or len(t)>440: continue
            dec_in=mx.array(t[:-1])[None]; labels=mx.array(t[1:])[None]
            lmask=mx.array([0.0]*(len(prefix)-1)+[1.0]*(len(t)-len(prefix)))[None]
            loss,grads=lag(model, mel, dec_in, labels, lmask)
            opt.update(model, grads); mx.eval(model.parameters(), opt.state)
            run+=float(loss); step+=1
            if step%50==0:
                print("ep%d step%d loss %.3f (%.1f clips/s)"%(ep,step,run/50,step/(time.time()-t0)),flush=True); run=0.0
            if step%CKPT==0:
                save(out+".ckpt"); print("  checkpoint -> %s.ckpt (step %d)"%(out,step),flush=True)
    save(out)
    print("saved LoRA -> %s (%d steps, %.0fs)"%(out,step,time.time()-t0),flush=True)

if __name__=="__main__": main()
