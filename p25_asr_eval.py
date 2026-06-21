#!/usr/bin/env python3
# Measure ASR headroom on REAL dispatch audio (archived by p25_live_proc.py -> ~/p25_realaudio).
# Reference = distil-large-v3.5 (the teacher the user chose). Two reads that decide deploy-vs-distill:
#   (1) AGREEMENT gap: on clips medium.en transcribed, mean WER(stock medium.en vs teacher). High =
#       teacher meaningfully disagrees -> distillation/upgrade headroom.
#   (2) RECOVERY: on clips medium.en returned EMPTY, how often the teacher produces text -> pure gain
#       (the teacher hears what medium.en gave up on). This is the strongest signal.
#   /home/swannman/wh-venv/bin/python p25_asr_eval.py [n_clips] [P25_WHISPER_REF=distil-large-v3.5]
import os, sys, json, numpy as np, soundfile as sf
from faster_whisper import WhisperModel

ARCH = os.path.expanduser("~/p25_realaudio")
REF  = os.environ.get("P25_WHISPER_REF", "distil-large-v3.5")

def wer(ref, hyp):
    r = ref.lower().split(); h = hyp.lower().split()
    if not r: return 1.0 if h else 0.0
    d = np.zeros((len(r) + 1, len(h) + 1))
    d[:, 0] = np.arange(len(r) + 1); d[0, :] = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i-1, j] + 1, d[i, j-1] + 1, d[i-1, j-1] + (r[i-1] != h[j-1]))
    return d[len(r), len(h)] / len(r)

def transcribe(m, path):
    x, sr = sf.read(path, dtype="float32")
    segs, _ = m.transcribe(x, language="en", beam_size=2, vad_filter=True,
                           condition_on_previous_text=False, no_speech_threshold=0.6,
                           compression_ratio_threshold=2.2)
    return " ".join(s.text.strip() for s in segs).strip()

def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rows = [json.loads(l) for l in open(ARCH + "/manifest.jsonl")][-n:]
    m = WhisperModel(REF, device="cpu", compute_type="int8", cpu_threads=4)
    agree_tot = 0.0; agree_n = 0
    recov = empty = 0
    show_dis = []; show_rec = []
    for r in rows:
        stock = (r.get("stock") or "").strip()
        try: ref = transcribe(m, r["audio"])
        except Exception: continue
        if stock:
            e = wer(ref, stock); agree_tot += e; agree_n += 1
            if e > 0.4 and len(show_dis) < 12: show_dis.append((r, stock, ref, e))
        else:
            empty += 1
            if ref.strip():
                recov += 1
                if len(show_rec) < 12: show_rec.append((r, ref))
    print("REAL-dispatch ASR headroom  (clips=%d, teacher=%s)\n" % (len(rows), REF))
    print("(1) AGREEMENT: on %d clips medium.en transcribed, mean WER vs teacher = %.3f" %
          (agree_n, agree_tot / max(1, agree_n)))
    print("    (high -> teacher disagrees a lot -> upgrade/distill headroom)")
    print("(2) RECOVERY: medium.en EMPTY on %d clips; teacher recovered text on %d (%.0f%%)" %
          (empty, recov, 100 * recov / max(1, empty)))
    print("    (these are clips medium.en gave up on -> pure gain if teacher is right)\n")
    if show_rec:
        print("--- RECOVERED (medium.en empty, teacher heard something) ---")
        for r, ref in show_rec[:8]:
            print("  [%s] %s" % (r.get("label", "")[:22], ref[:95]))
        print()
    if show_dis:
        print("--- BIGGEST DISAGREEMENTS ---")
        for r, stock, ref, e in sorted(show_dis, key=lambda x: -x[3])[:6]:
            print("  [%s WER %.2f]" % (r.get("label", "")[:22], e))
            print("    medium.en:", stock[:90])
            print("    teacher  :", ref[:90]); print()

if __name__ == "__main__":
    main()
