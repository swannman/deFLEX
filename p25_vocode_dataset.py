#!/usr/bin/env python3
# Generate vocoder-aware ASR training data: clean speech corpus (LibriSpeech) -> AMBE+2 round-trip
# (p25_ambe_rt) -> inject the VALIDATED bursty repeat-then-mute frame dropouts (op25's ER-gate
# behavior, which reproduces our live garbling) -> (degraded 16 kHz wav, ground-truth transcript)
# pairs + manifest. Fine-tuning Whisper-medium on this targets erasure robustness -- the actual
# limiter (clean vocoded speech already transcribes fine; dropouts are what break it).
#   python3 p25_vocode_dataset.py <librispeech_dir> <out_dir> [max_clips]   (run on p340)
import os, sys, json, subprocess, glob, numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from math import gcd
RT="/tmp/p25_ambe_rt"; F=160

def to8k_s16(path, tmp):
    x,sr=sf.read(path, dtype="float32")
    if x.ndim>1: x=x.mean(1)
    g=gcd(int(sr),8000); x8=resample_poly(x, 8000//g, int(sr)//g)
    (np.clip(x8,-1,1)*32767).astype(np.int16).tofile(tmp)

def degrade(v, p_enter, blen, rng):
    """op25 frame-repeat(<=3)-then-mute under bursty fades -- reproduces the live dropout signature."""
    nf=len(v)//F
    if nf<1: return v
    fr=v[:nf*F].reshape(nf,F).astype(np.float32); y=fr.copy(); last=fr[0].copy(); run=0; fade=0
    for i in range(nf):
        if fade<=0 and rng.random()<p_enter: fade=max(1,int(rng.poisson(blen)))
        if fade>0: y[i]=last if run<3 else 0.0; run+=1; fade-=1
        else: last=fr[i].copy(); run=0
    return y.reshape(-1)

def process(path, text, outdir, idx, rng):
    to8k_s16(path,"/tmp/_ds_in.s16")
    subprocess.run([RT,"/tmp/_ds_in.s16","/tmp/_ds_voc.s16"], stderr=subprocess.DEVNULL, timeout=60)
    v=np.fromfile("/tmp/_ds_voc.s16",np.int16).astype(np.float32)
    if len(v)<F*5: return None
    p=float(rng.uniform(0.04,0.22))                       # span the observed 70-95% yield range
    d=degrade(v,p,4,rng)
    d16=resample_poly(d/32768.0,2,1)                      # 8k -> 16k for Whisper
    out="%s/clip_%06d.wav"%(outdir,idx)
    sf.write(out, np.clip(d16,-1,1).astype(np.float32), 16000, subtype="PCM_16")  # half the disk
    return {"audio":out,"text":text,"dropout_p":round(p,3)}

def librispeech_items(root):
    for tr in glob.glob(os.path.join(root,"**","*.trans.txt"), recursive=True):
        d=os.path.dirname(tr)
        for line in open(tr):
            cid,_,txt=line.strip().partition(" ")
            fa=os.path.join(d,cid+".flac")
            if txt and os.path.exists(fa): yield fa, txt

def main():
    root=sys.argv[1]; out=sys.argv[2]; mx=int(sys.argv[3]) if len(sys.argv)>3 else 100000
    os.makedirs(out,exist_ok=True); rng=np.random.default_rng(0)
    man=open(os.path.join(out,"manifest.jsonl"),"w"); n=0
    for fa,txt in librispeech_items(root):
        if n>=mx: break
        try:
            r=process(fa,txt,out,n,rng)
            if r: man.write(json.dumps(r)+"\n"); n+=1
            if n%200==0: print("  %d clips"%n, flush=True)
        except Exception as e: print("skip %s: %s"%(os.path.basename(fa),repr(e)[:80]), flush=True)
    print("generated %d (degraded vocoded, transcript) pairs -> %s/manifest.jsonl"%(n,out))

if __name__=="__main__": main()
