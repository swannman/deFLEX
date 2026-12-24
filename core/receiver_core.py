#!/usr/bin/env python3
"""Shared decode-worker layer for the live receivers (GNU-Radio-free).

Holds the per-channel decode workers and their viewer-compatible log callbacks,
plus carrier planning helpers. A worker drains an mp.Queue of complex64 baseband
into a streaming decode core -- FLEXStream for FLEX, POCSAGStream for POCSAG --
and appends log lines. The SDR source + channelization that feed those queues
live in receiver_sdr.py (which imports GNU Radio); keeping them separate lets the
receivers' --file replay paths run without GNU Radio installed.
"""
import os
import sys
import json
import time
import queue
import inspect
import importlib

import numpy as np

CORE_DIR = os.path.dirname(os.path.abspath(__file__))

# Per-channel baseband rate. == flex_core.SAMP, so FLEXStream needs no resample;
# POCSAGStream resamples internally. One rate feeds both protocols.
CHAN_RATE  = 250_000
SAMP_RATE  = 2_500_000          # default SDR capture rate (/10 -> CHAN_RATE)
WINDOW_FR  = 32                 # FLEXStream window (>=16 reproduces batch)
ADVANCE_FR = 28                 # 4-frame overlap margin
LOG_DIR    = "/var/log/flex"
EN_FLOOR   = 0.45               # POCSAG english_score gate (is_clean_alpha)
# The channelizer hands samples to a worker in blocks of BLOCK_SAMPLES through a
# bounded queue. A FLEX window decode can hold the worker for several seconds
# and then the worker catches up, so the queue must absorb that burst: it holds
# QUEUE_SECONDS of signal. (It used to hold 1024 raw GNU Radio chunks, which is
# only a few seconds, and every window decode overflowed it -- about 6% of FLEX
# airtime was being thrown away.) Drop-oldest on full, counted.
BLOCK_SAMPLES   = 25_000        # 0.1 s
QUEUE_SECONDS   = 60
QUEUE_MAXBLOCKS = QUEUE_SECONDS * CHAN_RATE // BLOCK_SAMPLES


def load_cores(core_dir=None):
    """Import (flex_core, pocsag_core) from `core_dir` (default: this directory).

    The decoders are imported here, inside the worker process, rather than at
    module import, so that one receiver can run two different versions of them
    side by side -- a production worker on one directory and a shadow worker on
    another -- without the module names colliding."""
    d = os.path.abspath(core_dir or CORE_DIR)
    for name in ("paging_core", "flex_numba", "flex_core", "pocsag_core"):
        sys.modules.pop(name, None)
    sys.path.insert(0, d)
    try:
        F = importlib.import_module("flex_core")
        P = importlib.import_module("pocsag_core")
    finally:
        sys.path.remove(d)
    return F, P


def _escape(body):
    return (body.decode("ascii", "replace")
            .replace("\\", "\\\\").replace("\n", "\\n")
            .replace("\r", "\\r").replace("\t", "\\t"))


def make_flex_on_page(carrier, lf):
    """FLEX log line: <ts> FLEX|<carrier>|<slot>|<tier>|<capcode>|ALN|<body>. ALN only.
    Field 5 = the real recipient capcode (from parse_capcode), matching POCSAG's layout."""
    def on_page(rec):
        slot, typ, body, tier, pr, en, cap = rec
        if typ != "ALN":
            return
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        line = "%s FLEX|%d|%d|%s|%d|ALN|%s" % (ts, carrier, slot, tier, cap, _escape(body))
        lf.write(line + "\n") if lf else print(line)
    return on_page


def make_flex_on_meta(carrier, mf):
    """Fragment-metadata sidecar, one JSON object per line: every distinct alpha
    fragment the decoder saw that passed its checksum (or that the old rule
    would have emitted), with its slot, capcode, fragment flags (frag 3 = first
    fragment; cont 1 = more follow; msgno), checksum result, tiers and text.
    Join to the main log on (carrier, slot, cap)."""
    def on_meta(d):
        d = dict(d, ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), carrier=carrier,
                 body=_escape(d["body"]))
        m = d.get("margin")
        d["margin"] = round(m, 3) if isinstance(m, float) and m == m else None
        mf.write(json.dumps(d, separators=(",", ":")) + "\n")
    return on_meta


def make_pocsag_on_page(carrier, lf, is_clean_alpha=None):
    """POCSAG log line: <ts> FLEX|<carrier>|0|A|<capcode>|ALN|<body>. The real RIC
    goes in the viewer's dedup field; gated by english_score (is_clean_alpha)."""
    if is_clean_alpha is None:
        import pocsag_core
        is_clean_alpha = pocsag_core.is_clean_alpha
    def on_page(rec):
        addr, func, text = rec
        if not is_clean_alpha(text, EN_FLOOR):
            return
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        line = "%s FLEX|%d|0|A|%d|ALN|%s" % (ts, carrier, addr, _escape(text))
        lf.write(line + "\n") if lf else print(line)
    return on_page


class _Counter:
    """Counts pages without keeping them. The stream decoders append every page
    to `decoder.pages`; left alone that list (and FLEX's de-dup set) grows for
    as long as the receiver runs -- gigabytes over months. The receiver only
    needs the count, so after each feed we take the new pages off the list and
    trim de-dup keys that are too old to matter."""
    def __init__(self, decoder, pages_val):
        self.d, self.v, self.n = decoder, pages_val, 0

    def update(self):
        d = self.d
        self.n += len(d.pages)
        d.pages.clear()
        seen = getattr(d, "seen", None)
        if seen is not None and len(seen) > 8192:      # FLEX: keys are (slot, typ, body)
            lo = max(k[0] for k in seen) - 512
            d.seen = {k for k in seen if k[0] >= lo}
        if self.v is not None:
            self.v.value = self.n


def _pump(q, decoder, pages_val):
    """Drain the mp.Queue into a streaming decoder, coalescing any backlog into
    one feed() so the scheduler sees big blocks. None on the queue = EOF."""
    count = _Counter(decoder, pages_val)
    while True:
        try:
            chunk = q.get(timeout=0.5)
        except queue.Empty:
            continue
        if chunk is None:
            decoder.flush()
            count.update()
            return
        chunks = [chunk]
        eof = False
        try:
            while True:
                c = q.get_nowait()
                if c is None:
                    eof = True
                    break
                chunks.append(c)
        except queue.Empty:
            pass
        decoder.feed(chunks[0] if len(chunks) == 1 else np.concatenate(chunks))
        count.update()
        if eof:
            decoder.flush()
            count.update()
            return


def _accepts(cls, name):
    return name in inspect.signature(cls.__init__).parameters


def flex_worker(carrier, q, log_path, pages_val=None, inv=False, core_dir=None,
                meta_path=None):
    F, _ = load_cores(core_dir)
    lf = open(log_path, "a", buffering=1) if log_path else None
    kw = {}
    if meta_path and _accepts(F.FLEXStream, "on_meta"):
        kw["on_meta"] = make_flex_on_meta(carrier, open(meta_path, "a", buffering=1))
    sd = F.FLEXStream(cfg=dict(in_rate=CHAN_RATE, inv=inv),
                      window_frames=WINDOW_FR, advance_frames=ADVANCE_FR,
                      on_page=make_flex_on_page(carrier, lf), **kw)
    _pump(q, sd, pages_val)


def pocsag_worker(carrier, q, log_path, pages_val=None, core_dir=None):
    _, P = load_cores(core_dir)
    lf = open(log_path, "a", buffering=1) if log_path else None
    ps = P.POCSAGStream(in_rate=CHAN_RATE,
                        on_page=make_pocsag_on_page(carrier, lf, P.is_clean_alpha))
    _pump(q, ps, pages_val)


# --- carrier planning -------------------------------------------------------

def assign(flex_carriers, pocsag_carriers):
    """-> {carrier_hz: ['flex'|'pocsag', ...]} over the union of both lists."""
    flex_set, pocsag_set = set(flex_carriers), set(pocsag_carriers)
    out = {}
    for c in sorted(flex_set | pocsag_set):
        protos = []
        if c in flex_set:
            protos.append("flex")
        if c in pocsag_set:
            protos.append("pocsag")
        out[c] = protos
    return out


def check_in_band(carriers, center, samp_rate):
    """Carriers must fall within the SDR capture window. Returns the offenders."""
    half = samp_rate / 2
    return [c for c in carriers if abs(c - center) > half]


def parse_gain(spec):
    """Parse a --gain string into the form build_source expects (kept here so the
    GR-free dry-run path can parse without importing GNU Radio):
      None         -> None   (use the per-driver default in build_source)
      'agc'        -> 'agc'   (hardware AGC)
      '37'         -> 37.0    (overall gain in dB; Soapy distributes across stages)
      'LNA=14,MIX=12,VGA=11' -> {'LNA':14.0,'MIX':12.0,'VGA':11.0}  (per element)
    """
    if spec is None:
        return None
    spec = spec.strip()
    if spec.lower() == "agc":
        return "agc"
    if "=" in spec:
        out = {}
        for tok in spec.split(","):
            if tok.strip():
                k, v = tok.split("=", 1)
                out[k.strip()] = float(v)
        return out
    return float(spec)


def plan_text(flex_carriers, pocsag_carriers, center, samp_rate, driver):
    """Human-readable channelization plan for --dry-run (no SDR access)."""
    a = assign(flex_carriers, pocsag_carriers)
    lines = [f"driver={driver} center={center/1e6:.4f} MHz "
             f"samp_rate={samp_rate/1e6:.2f} MS/s -> {len(a)} carriers @ "
             f"{CHAN_RATE/1e3:.0f} kHz"]
    for c, protos in a.items():
        lines.append(f"  {c/1e6:9.4f} MHz  offset {(c-center)/1e3:+8.1f} kHz  "
                     f"-> {'+'.join(protos)}")
    oob = check_in_band(list(a), center, samp_rate)
    if oob:
        lines.append(f"  !! OUT OF BAND (>{samp_rate/2/1e6:.2f} MHz from center): "
                     f"{[round(c/1e6, 4) for c in oob]}")
    return "\n".join(lines)
