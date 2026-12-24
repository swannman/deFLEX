#!/usr/bin/env python3
"""SDR + channelization layer (GNU Radio) for the live receivers.

One SoapySDR source is tuned to a center frequency and split into N carriers --
one freq_xlate each, decimated to receiver_core.CHAN_RATE -- with a drop-oldest
RingSink delivering each carrier's baseband to its decode worker process(es).
run_live() wires this up and spawns one receiver_core worker per (carrier,
protocol). Importing this module requires GNU Radio; the --file replay paths in
the receivers avoid it by using receiver_core / the decode cores directly.
"""
import os
import sys
import time
import queue
import collections
import multiprocessing as mp

import numpy as np
from gnuradio import gr, filter, soapy
from gnuradio.filter import firdes

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import receiver_core as RC


class RingSink(gr.sync_block):
    """complex64 sink -> one or more mp.Queues (drop-oldest per queue). Runs in
    the parent flowgraph process; the queues carry copied blocks to worker
    PROCESSES. Multiple queues = one carrier fanned to several workers (two
    protocols on one frequency, or a production and a shadow decoder).

    GNU Radio calls work() with whatever it has -- often a few hundred samples --
    so samples are gathered into blocks of RC.BLOCK_SAMPLES before they are
    queued. That keeps queue depth meaningful in seconds and cuts per-item
    overhead. `dropped[i]` counts blocks lost on queue i; `dropped_chunks` is
    queue 0, the production worker."""

    def __init__(self, tag, queues):
        gr.sync_block.__init__(self, name=f"ring_{tag}",
                               in_sig=[np.complex64], out_sig=None)
        self.queues = queues
        self.dropped = [0] * len(queues)
        self._parts = []
        self._have = 0
        self._pw = collections.deque(maxlen=2048)   # recent chunk mean-power -> RSSI/SNR

    @property
    def dropped_chunks(self):
        return self.dropped[0]

    def work(self, input_items, output_items):
        x = np.asarray(input_items[0], dtype=np.complex64).copy()
        if len(x):
            self._pw.append(float(np.mean(x.real.astype(np.float64)**2 + x.imag.astype(np.float64)**2)))
            self._parts.append(x)
            self._have += len(x)
        if self._have >= RC.BLOCK_SAMPLES:
            blk = self._parts[0] if len(self._parts) == 1 else np.concatenate(self._parts)
            self._parts = []
            self._have = 0
            for i, q in enumerate(self.queues):
                try:
                    q.put_nowait(blk)
                except queue.Full:
                    try:
                        q.get_nowait()
                        self.dropped[i] += 1
                    except queue.Empty:
                        pass
                    try:
                        q.put_nowait(blk)
                    except queue.Full:
                        pass
        return len(input_items[0])

    def rf_stats(self):
        if not self._pw:
            return (None, None, None)
        a = np.array(self._pw)
        noise = 10.0*np.log10(np.percentile(a, 10) + 1e-20)
        peak  = 10.0*np.log10(np.percentile(a, 99) + 1e-20)
        return (round(float(noise), 1), round(float(peak), 1), round(float(peak - noise), 1))


# Per-driver default gain when --gain is not given. AGC pumps on the noise floor
# and corrupts marginal paging bursts, so sdrplay/airspy use fixed manual gain;
# rtlsdr keeps AGC. Each value is 'agc', an overall dB number, or {element: value}.
_DEFAULT_GAIN = {
    "sdrplay": {"RFGR": 4, "IFGR": 25},
    "airspy":  {"LNA": 14, "MIX": 12, "VGA": 11},   # 0-15 each, ~37 dB total
    "rtlsdr":  "agc",
}
_DEFAULT_ANTENNA = {"sdrplay": "Antenna A"}


def build_osmo_source(center, samp_rate, gain=None, ppm=None, device="rtl=0"):
    """gr-osmosdr (native librtlsdr) source for the RTL-SDR, bypassing gr-soapy.
    The RTL exposes a single LNA tuner-gain stage (0-49.6 dB) plus IF/BB gain;
    we drive only the tuner gain and leave IF/BB at osmosdr defaults. AGC when
    gain is None/'agc'. Used because gr-soapy delivered no decodes on 453.900
    at any gain while the native path does."""
    import osmosdr
    src = osmosdr.source(args=device)
    src.set_sample_rate(samp_rate)
    src.set_center_freq(center, 0)
    if ppm is not None:
        src.set_freq_corr(float(ppm), 0)
    g = gain if gain is not None else _DEFAULT_GAIN.get("rtlsdr", "agc")
    if g == "agc":
        src.set_gain_mode(True, 0)
    else:
        src.set_gain_mode(False, 0)
        val = float(next(iter(g.values()))) if isinstance(g, dict) else float(g)
        src.set_gain(val, 0)
    return src


def build_source(driver, center, samp_rate, gain=None, antenna=None,
                 ppm=None, bandwidth=None):
    """SoapySDR source for `driver`, tuned to `center`. All knobs default per
    driver (see _DEFAULT_GAIN/_DEFAULT_ANTENNA) and are overridable:
      gain      -- 'agc', an overall dB float, or a {element: value} dict
      antenna   -- antenna port name
      ppm       -- frequency correction (ppm), optional/driver-dependent
      bandwidth -- analog filter bandwidth (Hz), optional/driver-dependent
    """
    if driver == "rtlsdr":
        return build_osmo_source(center, samp_rate, gain=gain, ppm=ppm)
    src = soapy.source(f"driver={driver}", "fc32", 1, "", "", [""], [""])
    src.set_sample_rate(0, samp_rate)
    src.set_frequency(0, center)

    g = gain if gain is not None else _DEFAULT_GAIN.get(driver, "agc")
    if g == "agc":
        src.set_gain_mode(0, True)
    else:
        src.set_gain_mode(0, False)
        if isinstance(g, dict):
            for elem, val in g.items():
                src.set_gain(0, elem, float(val))
        else:
            src.set_gain(0, float(g))       # overall gain; Soapy distributes

    ant = antenna if antenna is not None else _DEFAULT_ANTENNA.get(driver)
    if ant:
        src.set_antenna(0, ant)
    # ppm / bandwidth are not supported by every driver or gr-soapy build; apply
    # defensively so an unsupported knob warns rather than crashes the receiver.
    if ppm is not None:
        try:
            src.set_frequency_correction(0, float(ppm))
        except (AttributeError, RuntimeError) as e:
            print(f"warning: --ppm not applied ({e})", file=sys.stderr)
    if bandwidth is not None:
        try:
            src.set_bandwidth(0, float(bandwidth))
        except (AttributeError, RuntimeError) as e:
            print(f"warning: --bandwidth not applied ({e})", file=sys.stderr)
    return src


def build_channelizer(carrier_queues, center, samp_rate, driver, gain=None,
                      antenna=None, ppm=None, bandwidth=None,
                      fm_carriers=None, fm_base_port=7001, fm_rate=25000):
    """source -> per-carrier freq_xlate(decimate to CHAN_RATE) -> RingSink.
    carrier_queues: {carrier_hz: [queue, ...]}. Returns a startable top_block
    with .rings[carrier] for drop-stats."""
    tb = gr.top_block("receiver")
    src = build_source(driver, center, samp_rate, gain=gain, antenna=antenna,
                       ppm=ppm, bandwidth=bandwidth)
    decim = int(round(samp_rate / RC.CHAN_RATE))
    # Wide 60 kHz transition keeps the tap count low (~137); after decimation the
    # first alias folds in near CHAN_RATE-9000 ~= 241 kHz, leaving huge guard.
    taps = firdes.low_pass(1.0, samp_rate, 9000, 60000)
    tb.rings = {}
    tb._blocks = []
    for carrier, queues in carrier_queues.items():
        xlate = filter.freq_xlating_fir_filter_ccc(decim, taps, carrier - center, samp_rate)
        ring = RingSink(carrier, queues)
        tb.connect(src, xlate, ring)
        tb.rings[carrier] = ring
        tb._blocks += [xlate, ring]
    # --- optional analog-FM voice channels -> TCP servers (for the Whisper monitor).
    # Two-stage decimation: wide-transition xlate to CHAN_RATE (cheap at samp_rate),
    # then a narrow voice LPF to fm_rate before the FM discriminator.
    if fm_carriers:
        from gnuradio import blocks, analog, zeromq
        d2 = int(round(RC.CHAN_RATE / fm_rate))
        vt = firdes.low_pass(1.0, RC.CHAN_RATE, 6500, 6000)
        tb.fm_ports = {}
        for i, fc in enumerate(fm_carriers):
            port = fm_base_port + i
            xl = filter.freq_xlating_fir_filter_ccf(decim, taps, float(fc - center), samp_rate)
            lp = filter.fir_filter_ccf(d2, vt)
            quad = analog.quadrature_demod_cf(0.8)   # NBFM +-5kHz dev at fm_rate
            deemph = analog.fm_deemph(fm_rate, 75e-6)   # restores FM-quieting detection + cleaner audio
            f2s = blocks.float_to_short(1, 16000.0)
            zsink = zeromq.pub_sink(gr.sizeof_short, 1, "tcp://127.0.0.1:%d" % port, 100, False, -1)
            tb.connect(src, xl, lp, quad, deemph, f2s, zsink)
            tb.fm_ports[fc] = port
            tb._blocks += [xl, lp, quad, deemph, f2s, zsink]
            # debug: publish the pre-demod complex baseband (fm_rate) for selected carriers
            if str(int(fc)) in os.environ.get("FM_IQ_DEBUG", "").split(","):
                iqsink = zeromq.pub_sink(gr.sizeof_gr_complex, 1, "tcp://127.0.0.1:%d" % (port + 900), 100, False, -1)
                tb.connect(lp, iqsink)
                tb._blocks += [iqsink]
                # wide debug IQ: stage-1 baseband (CHAN_RATE 250 kHz, +-125 kHz) for spur/SNR analysis
                wiqsink = zeromq.pub_sink(gr.sizeof_gr_complex, 1, "tcp://127.0.0.1:%d" % (port + 901), 100, False, -1)
                tb.connect(xl, wiqsink)
                tb._blocks += [wiqsink]
    return tb


def run_live(flex_carriers, pocsag_carriers, center, samp_rate=RC.SAMP_RATE,
             driver="sdrplay", log_dir=RC.LOG_DIR, inv=False,
             gain=None, antenna=None, ppm=None, bandwidth=None,
             fm_carriers=None, fm_base_port=7001,
             core_dir=None, meta_dir=None, shadow_core=None, shadow_log=None):
    """Tune one SDR to `center`, channelize, and spawn one worker process per
    (carrier, protocol). Blocks until KeyboardInterrupt. `inv` flips FLEX tone
    polarity for a spectrally-mirrored capture (POCSAG auto-detects polarity).
    gain/antenna/ppm/bandwidth override the per-driver SDR defaults (see
    build_source).

    core_dir     decoder modules for the production workers (default: this dir)
    meta_dir     if set, FLEX workers write <carrier>.flexmeta.jsonl there
    shadow_core  if set, a second worker per (carrier, protocol) runs the
                 decoders from this directory on the same samples and logs to
                 shadow_log, so a new decoder can be compared with the
                 production one on live traffic without affecting it"""
    a = RC.assign(flex_carriers, pocsag_carriers)
    oob = RC.check_in_band(list(a) + list(fm_carriers or []), center, samp_rate)
    if oob:
        raise SystemExit(f"carriers outside the {samp_rate/1e6:.1f} MHz window around "
                         f"{center/1e6:.4f} MHz: {[round(c/1e6, 4) for c in oob]} MHz")
    os.makedirs(log_dir, exist_ok=True)
    if shadow_core:
        if not shadow_log:
            raise SystemExit("--shadow-core needs --shadow-log")
        os.makedirs(shadow_log, exist_ok=True)
    if meta_dir:
        os.makedirs(meta_dir, exist_ok=True)

    carrier_queues = {}
    procs = []
    pages = {}                      # (carrier, proto) -> mp.Value
    spages = {}                     # same, shadow workers
    prod_procs, shadow_procs = [], []
    shadow_reported = set()

    def spawn(carrier, proto, cdir, ldir, mdir):
        q = mp.Queue(maxsize=RC.QUEUE_MAXBLOCKS)
        pv = mp.Value('i', 0)
        if proto == "flex":
            meta = f"{mdir}/{carrier}.flexmeta.jsonl" if mdir else None
            target, args = RC.flex_worker, (carrier, q, f"{ldir}/{carrier}.flexdec.log", pv, inv, cdir, meta)
        else:
            target, args = RC.pocsag_worker, (carrier, q, f"{ldir}/{carrier}.pocsag.log", pv, cdir)
        p = mp.Process(target=target, args=args, daemon=True)
        p.start()
        procs.append(p)
        (shadow_procs if cdir is shadow_core and shadow_core else prod_procs).append(p)
        return q, pv

    for carrier, protos in a.items():
        qs = []
        for proto in protos:                       # production workers first: queue 0 = production
            q, pages[(carrier, proto)] = spawn(carrier, proto, core_dir, log_dir, meta_dir)
            qs.append(q)
        if shadow_core:
            for proto in protos:
                q, spages[(carrier, proto)] = spawn(carrier, proto, shadow_core, shadow_log, shadow_log)
                qs.append(q)
        carrier_queues[carrier] = qs

    tb = build_channelizer(carrier_queues, center, samp_rate, driver, gain=gain,
                           antenna=antenna, ppm=ppm, bandwidth=bandwidth,
                           fm_carriers=fm_carriers, fm_base_port=fm_base_port)
    nflex = sum(1 for v in a.values() if "flex" in v)
    npoc = sum(1 for v in a.values() if "pocsag" in v)
    if fm_carriers:
        print(f"  + {len(fm_carriers)} analog-FM voice channels -> TCP {fm_base_port}-{fm_base_port+len(fm_carriers)-1}", file=sys.stderr, flush=True)
    print(f"receiver LIVE: {driver} @ {center/1e6:.4f} MHz, {samp_rate} S/s -> "
          f"{len(a)} carriers ({nflex} FLEX, {npoc} POCSAG) @ {RC.CHAN_RATE} Hz -> "
          f"worker PROCESSES core={core_dir or RC.CORE_DIR}"
          + (f" shadow={shadow_core} -> {shadow_log}" if shadow_core else ""),
          file=sys.stderr, flush=True)
    tb.start()
    try:
        while True:
            time.sleep(30)
            pgs = {f"{c/1e6:.4f}:{pr}": v.value for (c, pr), v in pages.items()}
            drops = {round(c/1e6, 4): tb.rings[c].dropped_chunks for c in carrier_queues}
            rf = {round(c/1e6, 4): tb.rings[c].rf_stats() for c in carrier_queues}
            # This line is parsed by the watchdog and the metrics pusher: keep its shape.
            print(f"[recv] pages={pgs} dropped={drops} rf={rf}", file=sys.stderr, flush=True)
            if shadow_core:
                sp = {f"{c/1e6:.4f}:{pr}": v.value for (c, pr), v in spages.items()}
                sd = {round(c/1e6, 4): sum(tb.rings[c].dropped[len(a[c]):]) for c in carrier_queues}
                print(f"[shadow] pages={sp} dropped={sd}", file=sys.stderr, flush=True)
            for p in shadow_procs:                     # a shadow failure must never touch production
                if not p.is_alive() and p.pid not in shadow_reported:
                    shadow_reported.add(p.pid)
                    print(f"[shadow] worker {p.pid} exited (code {p.exitcode}); production unaffected",
                          file=sys.stderr, flush=True)
            dead = [p.pid for p in prod_procs if not p.is_alive()]
            if dead:
                # A decode worker died: exit non-zero so systemd restarts the receiver
                # rather than leaving a carrier silently undecoded.
                print(f"worker process(es) {dead} exited; stopping receiver", file=sys.stderr, flush=True)
                tb.stop(); tb.wait()
                sys.exit(1)
    except KeyboardInterrupt:
        tb.stop(); tb.wait()
        for qs in carrier_queues.values():
            for q in qs:
                q.put(None)
        for p in procs:
            p.join(timeout=5)
