#!/usr/bin/env python3
# Evaluate the LoRA fine-tune vs stock Whisper-medium.en on held-out dropout-degraded vocoded clips
# (WER vs ground truth) and on real P25 captures (qualitative). Greedy decode with the LoRA-injected
# model.  /tmp/whisper-venv/bin/python eval_lora_mlx.py <manifest.jsonl> <lora.npz> [n_heldout]
import sys, json, numpy as np, soundfile as sf
import mlx.core as mx
from mlx_whisper.load_models import load_model
from mlx_whisper.audio import log_mel_spectrogram, pad_or_trim, N_SAMPLES, N_FRAMES
from mlx_whisper.tokenizer import get_tokenizer
from train_lora_mlx import LoRALinear, inject, REPO

def load_lora(model, path):
    w=np.load(path)
    for i,blk in enumerate(model.decoder.blocks):
        for an,attn in (("attn",blk.attn),("cross",blk.cross_attn)):
            if attn is None: continue
            for pn in ("query","value"):
                m=getattr(attn,pn)
                m.lora_a=mx.array(w["d%d.%s.%s.a"%(i,an,pn)]); m.lora_b=mx.array(w["d%d.%s.%s.b"%(i,an,pn)])

def greedy(model, mel, prefix, eot, maxlen=220):
    feats=model.encoder(mel); toks=list(prefix); gen=[]; seen=set()
    for _ in range(maxlen):
        lg=model.logits(mx.array(toks)[None], feats)
        nx=int(mx.argmax(lg[0,-1]).item())
        if nx==eot: break
        gen.append(nx)
        if len(gen)>=3:                               # no-repeat-3gram: stop runaway loops
            g3=tuple(gen[-3:])
            if g3 in seen: break
            seen.add(g3)
        toks.append(nx)
    return gen

def wer(ref, hyp):
    r=ref.upper().split(); h=hyp.upper().split()
    d=np.zeros((len(r)+1,len(h)+1))
    d[:,0]=np.arange(len(r)+1); d[0,:]=np.arange(len(h)+1)
    for i in range(1,len(r)+1):
        for j in range(1,len(h)+1):
            d[i,j]=min(d[i-1,j]+1, d[i,j-1]+1, d[i-1,j-1]+(r[i-1]!=h[j-1]))
    return d[len(r),len(h)]/max(1,len(r))

def main():
    man=sys.argv[1]; lora=sys.argv[2]; n=int(sys.argv[3]) if len(sys.argv)>3 else 120
    base=load_model(REPO, dtype=mx.float32)
    tok=get_tokenizer(base.is_multilingual, language="en", task="transcribe")
    prefix=list(tok.sot_sequence_including_notimestamps); eot=tok.eot; nmels=base.dims.n_mels
    lm=load_model(REPO, dtype=mx.float32); lm.freeze(); inject(lm,8,16); load_lora(lm,lora)
    items=[json.loads(l) for l in open(man)][-n:]
    ws=wl=0.0; nw=0; show=[]
    for it in items:
        try: a,_=sf.read(it["audio"],dtype="float32")
        except Exception: continue
        mel=pad_or_trim(log_mel_spectrogram(mx.array(a),n_mels=nmels,padding=N_SAMPLES),N_FRAMES,axis=-2)[None].astype(mx.float32)
        hs=tok.decode(greedy(base,mel,prefix,eot)).strip()
        hl=tok.decode(greedy(lm,mel,prefix,eot)).strip()
        es,el=wer(it["text"],hs),wer(it["text"],hl)
        ws+=es; wl+=el; nw+=1
        if len(show)<6 and es>el: show.append((it["text"],hs,hl))
    print("\nheld-out WER (n=%d):  STOCK %.3f   LoRA %.3f   (%.0f%% relative %s)"%(
        nw,ws/nw,wl/nw,100*abs(ws-wl)/max(ws,1e-9),"improvement" if wl<ws else "regression"))
    for ref,hs,hl in show:
        print("  REF :",ref[:100]); print("  stock:",hs[:100]); print("  LoRA :",hl[:100]); print()

if __name__=="__main__": main()
