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
    the parent flowgraph process; the queues carry copied chunks to worker
    PROCESSES. Multiple queues = one carrier fanned to multiple protocol workers."""

    def __init__(self, tag, queues):
        gr.sync_block.__init__(self, name=f"ring_{tag}",
                               in_sig=[np.complex64], out_sig=None)
        self.queues = queues
        self.dropped_chunks = 0
        self._pw = collections.deque(maxlen=2048)   # recent chunk mean-power -> RSSI/SNR

    def work(self, input_items, output_items):
        x = np.asarray(input_items[0], dtype=np.complex64).copy()
        if len(x):
            self._pw.append(float(np.mean(x.real.astype(np.float64)**2 + x.imag.astype(np.float64)**2)))
        for q in self.queues:
            try:
                q.put_nowait(x)
            except queue.Full:
                try:
                    q.get_nowait()
                    self.dropped_chunks += 1
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(x)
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
             fm_carriers=None, fm_base_port=7001):
    """Tune one SDR to `center`, channelize, and spawn one worker process per
    (carrier, protocol). Blocks until KeyboardInterrupt. `inv` flips FLEX tone
    polarity for a spectrally-mirrored capture (POCSAG auto-detects polarity).
    gain/antenna/ppm/bandwidth override the per-driver SDR defaults (see
    build_source)."""
    a = RC.assign(flex_carriers, pocsag_carriers)
    oob = RC.check_in_band(list(a) + list(fm_carriers or []), center, samp_rate)
    if oob:
        raise SystemExit(f"carriers outside the {samp_rate/1e6:.1f} MHz window around "
                         f"{center/1e6:.4f} MHz: {[round(c/1e6, 4) for c in oob]} MHz")
    os.makedirs(log_dir, exist_ok=True)

    carrier_queues = {}
    procs = []
    pages = {}                      # (carrier, proto) -> mp.Value
    for carrier, protos in a.items():
        qs = []
        for proto in protos:
            q = mp.Queue(maxsize=RC.QUEUE_MAXCHUNKS)
            pv = mp.Value('i', 0)
            if proto == "flex":
                target, suffix, extra = RC.flex_worker, "flexdec", (inv,)
            else:
                target, suffix, extra = RC.pocsag_worker, "pocsag", ()
            p = mp.Process(target=target,
                           args=(carrier, q, f"{log_dir}/{carrier}.{suffix}.log", pv) + extra,
                           daemon=True)
            p.start()
            procs.append(p)
            pages[(carrier, proto)] = pv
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
          f"worker PROCESSES numba={RC.F._HAVE_NUMBA}", file=sys.stderr, flush=True)
    tb.start()
    try:
        while True:
            time.sleep(30)
            pgs = {f"{c/1e6:.4f}:{pr}": v.value for (c, pr), v in pages.items()}
            drops = {round(c/1e6, 4): tb.rings[c].dropped_chunks for c in carrier_queues}
            rf = {round(c/1e6, 4): tb.rings[c].rf_stats() for c in carrier_queues}
            print(f"[recv] pages={pgs} dropped={drops} rf={rf}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        tb.stop(); tb.wait()
        for qs in carrier_queues.values():
            for q in qs:
                q.put(None)
        for p in procs:
            p.join(timeout=5)
