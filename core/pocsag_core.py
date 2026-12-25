"""POCSAG (CCIR Radio Paging Code No. 1) alpha decoder CORE.

Sibling to flex_core.py for the paging rig: the importable library (decode
functions + constants). The batch CLI is pocsag_batch.py; the live
streaming wrapper (POCSAGStream) lives at the bottom of this file. Focus:
alphanumeric pages only (the 7-bit-ASCII message type) -- numeric/tone pages are
ignored.

=============================================================================
A PRIMER FOR THE READER WHO IS A SOFTWARE ENGINEER BUT NOT AN RF ENGINEER
=============================================================================
If you have never touched a radio, here is the whole journey a pager message
takes and exactly where this file joins it. Everything below is "just signal
processing on arrays of numbers" -- there is no analog magic hiding in here.

1. ENCODING THE BITS (done by the transmitter, far away).
   To send bits over the air a transmitter uses FSK -- frequency-shift keying.
   To send a 0 it nudges the carrier frequency one way; to send a 1 it nudges
   it the other. POCSAG uses TWO frequencies (2-FSK), about +/-4.5 kHz around
   the channel center (the DEVIATION constant). So "the data" is literally
   encoded as "is the instantaneous frequency high or low right now?".

2. WHAT THE RADIO HANDS US.
   The SDR (software-defined radio) gives us a stream of complex numbers --
   "I/Q samples" -- that represent the received signal as a rotating phasor
   (a unit-ish vector spinning in the complex plane). The *speed* at which that
   phasor rotates IS the instantaneous frequency. Our sample rate is 250 kHz,
   so we get 250000 of these complex numbers per second.

3. FM DEMODULATION (`fm_demod`): radio -> a 1-D wiggle.
   To recover "high tone vs low tone" we measure how far the phasor rotated
   between each adjacent pair of samples: angle(x[n] * conj(x[n-1])). A positive
   angle means it spun one way (one tone), negative the other. This collapses
   the 2-D complex stream into a 1-D real-valued signal -- the "demod" -- whose
   sign carries the bit. (This is the same math an analog FM radio's
   discriminator does; here it is two lines of numpy.)

4. SYMBOL TIMING (`_decimate_to_osr` + the phase search in `decode_demod`).
   The transmitter sends 1200 bits/second (the BAUD). At 250 kHz that is ~208
   samples per bit -- far more than we need. We resample so each bit ("symbol")
   spans exactly OSR=8 samples. But WHICH of those 8 samples best represents the
   bit? The middle of the bit is cleanest (the open centre of the "eye
   diagram"); the edges are where the signal is sliding between tones. Many
   receivers run a feedback loop (Mueller & Muller, Gardner, ...) to lock onto
   that centre. This decoder does something simpler and just as good, because the
   frame sync re-appears constantly: it tries ALL 8 sampling phases (and both tone
   polarities) and keeps whichever one makes the known sync word appear most
   often. See `decode_demod`.

5. ERROR CORRECTION (`_decode_word` -> paging_core BCH + Chase).
   The air is noisy, so POCSAG wraps every 32-bit codeword in a BCH(31,21)
   error-correcting code (+1 parity bit) able to FIX up to 2 flipped bits per
   word with no retransmission. Words that still fail get a second pass with
   "Chase" soft-decision decoding, which uses our per-bit confidence to guess
   which bits to flip. This is the single most important reason a weak page
   still decodes cleanly.

6. REASSEMBLY + SANITY GATE (`_scan_bits`, `_alpha_from_payloads`,
   `is_clean_alpha`). The corrected codewords are stitched back into the
   original 7-bit ASCII text, then screened so that FEC-manufactured nonsense
   never reaches the log.

=============================================================================
WHY THIS FILE SHARES paging_core
=============================================================================
POCSAG and FLEX share the *identical* BCH(31,21) codeword (generator 0x769).
The POCSAG frame-sync codeword 0x7CD215D8 and idle codeword 0x7A89C197 both
verify with zero syndrome under paging_core.bch3121, and paging_core.bch3121_chase
soft-decodes POCSAG words unchanged. english_score is reused for the
alpha-readability gate. That hard-won FEC + language code lives in one
protocol-neutral place (paging_core.py, imported here as PC); this file only
adds the POCSAG-specific framing on top.

=============================================================================
THE WIRE FORMAT (2-FSK NRZ)
=============================================================================
  preamble (>=576 alternating bits) -> [ FSC + 8 frames x 2 codewords ] repeated.
  A codeword is 32 bits, transmitted MSB first:
    bit31 (first sent) = flag : 0 = address codeword, 1 = message codeword
    address cw : bits30..13 = 18-bit address, bits12..11 = 2 function bits
    message cw : bits30..11 = 20 payload bits
    bits10..1  = 10 BCH check bits, bit0 = even parity
  Alpha text = payload bits of consecutive message codewords concatenated in
  transmission order, sliced into 7-bit chars LSB-first (first bit = char LSB).

  An important subtlety: POCSAG splits each batch into 8 numbered
  "frames", and a given pager only listens in the one frame its address hashes
  to (a power-saving trick -- the receiver can sleep the other 7/8 of the time).
  The 18-bit address carried in the codeword therefore DROPS its low 3 bits;
  those 3 bits are implied by WHICH frame slot the word arrived in. `_scan_bits`
  rebuilds the full capcode as (addr18 << 3) | frame_index.

Pipeline: complex baseband -> FM demod -> decimate to OSR samples/symbol ->
DC-block -> best-of-8 sampling phase (chosen by FSC correlation, not an M&M
loop) -> FSC-locked batch slicer -> per-codeword BCH (+Chase soft) ->
alpha assembly -> english gate.
"""
import sys
import collections
import difflib
import numpy as np
from scipy import signal

import paging_core as PC   # bch3121, bch3121_chase, english_score

# ---------------------------------------------------------------------------
# PROTOCOL CONSTANTS
# ---------------------------------------------------------------------------
# The Frame Sync Codeword (FSC) is a fixed 32-bit pattern the transmitter sends
# at the start of every batch. It is the lighthouse we steer by: finding it in
# the bit stream tells us both WHERE codewords begin and that our sampling/
# polarity choices are correct. IDLE is the filler word sent in unused slots --
# spotting it lets us close out a finished message. Both happen to be valid
# BCH(31,21) codewords (zero syndrome), which is how paging_core's BCH validates them.
FSC  = 0x7CD215D8     # frame sync codeword
IDLE = 0x7A89C197     # idle codeword
FSC_INV = FSC ^ 0xFFFFFFFF   # FSC with every bit flipped (the opposite polarity)

IN_RATE_DEFAULT = 250000   # SDR sample rate we expect at the input (Hz)
BAUD = 1200                # POCSAG-1200: 1200 bits (symbols) per second
# OSR = "oversampling ratio" = samples per symbol AFTER `_decimate_to_osr`.
# We deliberately keep 8 samples per bit (not 1) so the phase search in
# `decode_demod` has 8 candidate sampling instants to choose the eye-centre from.
OSR  = 8
DEVIATION = 4500.0    # FSK tone offset from center: POCSAG nominal +/-4.5 kHz

CW_BITS = 32          # every POCSAG codeword is 32 bits
BATCH_CWS = 16        # a batch = 8 frames x 2 codewords = 16 codewords after the FSC
PREAMBLE_MIN = 0      # we lock on the FSC directly; the preamble only helps timing

EN_FLOOR_DEFAULT = 0.45   # english_score gate; lowest real dispatch page = 0.49
ALPHA_MIN_LEN = 12        # real dispatches run 34+ chars. Sub-12 readable
                          # strings ('er St', 'Qf') are FEC fragments, never
                          # pages -- english_score alone rates a 2-char run 1.0.


def is_clean_alpha(text, en_floor=EN_FLOOR_DEFAULT):
    """Reliability gate shared by the receiver's log path and the stream
    validator: a real alpha page is long, all-printable, and English-like.
    Two failure modes slip past english_score on its own -- tiny strings
    (ratio-based score saturates) and printable-but-garbled runs carrying
    control bytes (e.g. '...\\x0f...') -- so screen length and control chars
    first. Embedded controls (other than TAB/CR/LF) only appear via FEC
    corruption, so any such byte fails the page."""
    if len(text) < ALPHA_MIN_LEN:
        return False
    if any((c < 32 and c not in (9, 10, 13)) or c == 127 for c in text):
        return False
    return PC.english_score(text) >= en_floor


# ---------------------------------------------------------------------------
# DSP FRONT-END: complex radio samples -> a clean 1-D symbol stream
# ---------------------------------------------------------------------------
# These three functions are the entire "analog" half of the decoder. After them
# we are working with a plain real-valued array where the SIGN of each sample is
# the received bit. Everything downstream is bit-twiddling and error correction.

PRE_RATE = 50000.0     # working rate for the pre-detection channel filter (Hz)
PRE_CUTOFF = 7500.0    # +/- passband: 4.5 kHz deviation + data sidebands + tuning error


def channel_filter(x, in_rate):
    """Narrow the channel to the POCSAG signal BEFORE the FM demodulator.

    An FM discriminator is a threshold device: its output SNR collapses once
    the noise in its INPUT bandwidth approaches the signal power, and filtering
    after the discriminator cannot undo that. The channelizer that feeds us is
    deliberately wide (cheap taps at the SDR rate; about 35 kHz of noise
    bandwidth), so demodulating its output directly gives away roughly 4 dB of
    sensitivity and lets an adjacent 25 kHz channel leak in. Here we decimate
    to ~50 kHz and low-pass to +/-7.5 kHz, which is all a +/-4.5 kHz, 1200 baud
    signal occupies. Returns (filtered, new_rate). The filter is applied
    zero-phase ('same'), so sample timing is unchanged."""
    dec = max(1, int(round(in_rate / PRE_RATE)))
    rate = in_rate / dec
    if dec > 1:
        x = signal.resample_poly(x, 1, dec)
    taps = signal.firwin(65, PRE_CUTOFF, fs=rate)
    return signal.fftconvolve(x, taps, mode="same"), rate


def fm_demod(x):
    """FM-demodulate complex baseband -> instantaneous frequency (rad/sample).

    The product x[n] * conj(x[n-1]) is a complex number whose ANGLE is exactly
    how far the received phasor rotated in one sample step. Rotation rate is
    frequency, and POCSAG put the data in the frequency (2-FSK), so this angle
    sequence IS the demodulated signal: positive = one tone, negative = the
    other. Two lines of numpy replace what an analog radio does with a
    discriminator circuit. Output is one shorter than the input (we need pairs)."""
    return np.angle(x[1:] * np.conj(x[:-1])).astype(np.float64)


def _decimate_to_osr(d, in_rate):
    """Resample the demod so each symbol is EXACTLY OSR samples wide.

    The input arrives at `in_rate` (e.g. 250 kHz) but a symbol is 1/BAUD seconds
    long, so symbols start at non-integer sample positions -- awkward to slice.
    We rationally resample to OSR*BAUD = 9600 samples/s, after which every symbol
    is precisely OSR=8 samples and symbol k starts at sample 8*k. resample_poly
    needs an integer up/down ratio, so we divide both by their GCD."""
    target = OSR * BAUD                         # 9600 for OSR=8, BAUD=1200
    g = np.gcd(int(round(in_rate)), target)
    up, down = target // g, int(round(in_rate)) // g
    return signal.resample_poly(d, up, down)


def _dc_block(y, span_syms=32):
    """Remove slow frequency offset so the decision boundary sits at zero.

    Problem: the transmitter's centre frequency and our SDR's tuner never match
    perfectly, so the whole demod sits shifted up or down by a slowly-drifting
    offset (a DC bias). If we sliced bits at exactly 0 with a nonzero bias, every
    bit could read the same. Fix: estimate that bias as a moving average ~32
    symbols long and subtract it, re-centring the signal on zero. POCSAG data is
    DC-balanced over a few symbols (roughly as many 0s as 1s), so the moving
    average tracks the offset, not the data, and symbol transitions survive."""
    n = int(span_syms * OSR)
    if n < 3 or n >= len(y):
        return y - np.mean(y)
    k = np.ones(n) / n
    base = signal.fftconvolve(y, k, mode="same")
    return y - base


# ---------------------------------------------------------------------------
# BIT / CODEWORD UTILITIES + ERROR CORRECTION
# ---------------------------------------------------------------------------

def _word_at(bits, n):
    """Pack the 32 bits starting at index n into one int, MSB first.

    POCSAG sends each codeword most-significant-bit first, so bits[n] is bit 31
    of the resulting word and bits[n+31] is bit 0. We just shift-and-or them in
    order, which naturally lands the first-received bit in the top position."""
    w = 0
    for i in range(CW_BITS):
        w = (w << 1) | int(bits[n + i])
    return w


def _hamming32(a, b):
    """Hamming distance: how many of the 32 bit positions differ between a and b.
    XOR sets a 1 wherever they disagree; popcount counts those 1s. Used to ask
    'is this received word close enough to the FSC to call it a sync?'."""
    return bin((a ^ b) & 0xFFFFFFFF).count("1")


def _decode_word(w, mag32, chase=True):
    """Error-correct one received codeword. Returns (corrected_word, ok).

    Two-stage, cheapest-first: try HARD BCH decoding (fixes <=2 bit errors from
    the bit pattern alone, very fast). If that fails and we have per-bit
    reliabilities (mag32), fall back to CHASE soft-decision decoding, which is
    allowed to fix more errors by trusting that the lowest-confidence bits are
    the likely culprits. `ok` is False only if both give up -- a genuinely
    corrupted word we must drop. (Both routines are paging_core's, shared with FLEX.)"""
    cw, q = _decode_word_q(w, mag32, chase)
    return cw, q > 0


# How much a decoded codeword can be trusted, highest first. Hard BCH with no or
# one corrected bit is nearly always right; a two-bit correction is right most
# of the time; a soft (Chase) decode of a word hard BCH rejected is a guess that
# is often wrong; 0 means nothing decoded.
Q_CLEAN, Q_ONE, Q_TWO, Q_SOFT, Q_FAIL = 4, 3, 2, 1, 0


def _decode_word_q(w, mag32, chase=True):
    """Like _decode_word but returns (corrected_word, quality) with quality one
    of Q_CLEAN / Q_ONE / Q_TWO / Q_SOFT / Q_FAIL."""
    cw, nerr = PC.bch3121(w)
    if nerr >= 0:
        return cw, (Q_CLEAN, Q_ONE, Q_TWO)[nerr]
    if chase and mag32 is not None:
        cw, metric = PC.bch3121_chase(w, mag32, L=4)
        if metric >= 0:
            return cw, Q_SOFT
    return w, Q_FAIL


UNKNOWN = ord("?")     # stands in for a character whose bits were lost


def _alpha_from_payloads(payload_bits):
    """Reassemble the 7-bit ASCII message text from a run of payload bits.

    Each message codeword contributed 20 payload bits (added MSB-first by
    _scan_pages). Concatenated across codewords, those bits form a continuous
    stream that POCSAG packs as 7-bit characters, LEAST-significant bit first.
    So we fill an accumulator low-bit-first, emit a char every 7 bits, and skip
    the NUL/EOT codes used purely as end-of-message padding.

    A bit value of -1 marks a bit from a codeword that could not be corrected.
    Keeping those 20 positions (instead of dropping the codeword) preserves the
    7-bit alignment of everything after it; any character touching an unknown
    bit comes out as '?'.

    payload_bits: list of message-bit ints (0/1, or -1 = unknown) in
    transmission order. 7-bit chars, LSB first (first bit = char LSB)."""
    chars = bytearray()
    acc = 0
    nb = 0
    unknown = False
    for bit in payload_bits:
        if bit < 0:
            unknown = True
        else:
            acc |= (bit & 1) << nb
        nb += 1
        if nb == 7:
            c = acc & 0x7F
            if unknown:
                chars.append(UNKNOWN)
            elif c not in (0x00, 0x04):      # NUL / EOT padding
                chars.append(c)
            acc = 0
            nb = 0
            unknown = False
    return bytes(chars)


def _text_from_cws(cws):
    """Message text from (payload20, quality) codewords; -1 payloads are unknown."""
    bits = []
    for v, _ in cws:
        if v < 0:
            bits.extend([-1] * 20)
        else:
            bits.extend((v >> b) & 1 for b in range(19, -1, -1))   # MSB first
    return _alpha_from_payloads(bits)


VOTE_SPAN_BITS = 30 * BAUD   # copies of one message arrive within this much air time
VOTE_MIN_CWS = 3             # too short to tell copies from coincidence
VOTE_AGREE = 0.75            # fraction of trusted codewords two pages must share to be copies


def _copies(a, b):
    """Are pages a and b copies of one message (sent to different addresses)?
    They are if, over the codewords both decoded with some confidence, at least
    VOTE_AGREE match position for position. Lengths may differ: a transmission
    that was cut short is compared over what it has."""
    n = min(len(a["cws"]), len(b["cws"]))
    if n < VOTE_MIN_CWS or abs(a["pos"] - b["pos"]) > VOTE_SPAN_BITS:
        return False
    both = same = 0
    for (va, qa), (vb, qb) in zip(a["cws"], b["cws"]):
        if qa >= Q_TWO and qb >= Q_TWO:
            both += 1
            same += va == vb
    return both >= VOTE_MIN_CWS and same >= VOTE_AGREE * both


def vote_copies(recs):
    """Repair weak codewords using other copies of the same message.

    Dispatch systems page one message to several addresses back to back, so the
    same message codewords go out three, five, nine times. POCSAG has no
    message checksum, and a soft-decoded codeword is often wrong, which is where
    garbled characters come from -- but each copy is garbled in a different
    place. So pages that are evidently copies of one another (see _copies) are
    compared position by position, and where one copy's codeword is weak (soft
    decoded, two-bit corrected, or missing) and another copy has that position
    with hard-decision confidence (clean or one corrected bit), the weak one is
    replaced. A codeword decoded with hard-decision confidence is never
    overridden, so copies that genuinely differ stay different. Text is rebuilt
    for every page that changed; returns the number of codewords replaced."""
    fixed = 0
    recs = [r for r in recs if r.get("cws")]
    groups = []                                   # lists of mutually-copy pages
    for r in recs:
        for g in groups:
            if _copies(g[0], r):
                g.append(r)
                break
        else:
            groups.append([r])
    for g in groups:
        if len(g) < 2:
            continue
        depth = max(len(r["cws"]) for r in g)
        for i in range(depth):
            tally = {}                             # value -> number of high-confidence copies
            for r in g:
                if i < len(r["cws"]):
                    v, q = r["cws"][i]
                    if q >= Q_ONE:
                        tally[v] = tally.get(v, 0) + 1
            if not tally:
                continue
            best, votes = max(tally.items(), key=lambda kv: kv[1])
            if sum(1 for n in tally.values() if n == votes) > 1:
                continue                           # trusted copies disagree: leave it
            for r in g:
                if i < len(r["cws"]):
                    v, q = r["cws"][i]
                    if v != best and q <= Q_TWO:
                        r["cws"] = list(r["cws"])
                        r["cws"][i] = (best, Q_ONE)
                        r["voted"] = r.get("voted", 0) + 1
                        fixed += 1
        for r in g:
            if r.get("voted"):
                r["text"] = _text_from_cws(r["cws"])
                r["nfail"] = sum(1 for v, _ in r["cws"] if v < 0)
    return fixed


_FSC_PM = np.array([1.0 if (FSC >> (CW_BITS - 1 - i)) & 1 else -1.0
                    for i in range(CW_BITS)], dtype=np.float32)


def _fsc_score(bits):
    """Count near-exact FSC matches in a bit stream -- our timing-quality score.

    The idea: of the OSR=8 candidate sampling phases, the one that lands in the
    open centre of the eye produces the fewest bit errors, so the known sync word
    shows up most often. We therefore RANK phases by 'how many clean FSCs does
    this phase produce', and `decode_demod` keeps the winner. No feedback loop
    needed because the sync word recurs every batch.

    Vectorised trick: map bits to +/-1 and cross-correlate with the FSC pattern.
    A 32-bit window's correlation equals CW_BITS minus twice its Hamming distance
    to the FSC, so a correlation >= CW_BITS-4 is exactly a <=2-bit match -- the
    same 2-error tolerance _scan_bits uses when it locks onto a real batch."""
    if len(bits) < CW_BITS:
        return 0
    pm = bits.astype(np.float32) * 2.0 - 1.0
    corr = np.correlate(pm, _FSC_PM, mode="valid")
    return int(np.count_nonzero(corr >= CW_BITS - 4))


def _fsc_hits(bits):
    """Bit positions where the stream is within 2 errors of the FSC."""
    if len(bits) < CW_BITS:
        return np.empty(0, dtype=np.int64)
    pm = bits.astype(np.float32) * 2.0 - 1.0
    corr = np.correlate(pm, _FSC_PM, mode="valid")
    return np.flatnonzero(corr >= CW_BITS - 4)


TX_GAP_BITS = 2 * BAUD     # sync words further apart than this are separate transmissions


def decode_demod(y, on_page=None, detail=False, trim_bits=0, vote=True):
    """Decode an oversampled, DC-blocked demod into alpha pages.

    This is where 'symbol timing recovery' happens, the cheap way. Two unknowns:
    (a) which of the OSR sampling phases is the eye centre, and (b) the FSK
    POLARITY -- whether a positive demod means bit 1 or bit 0. We brute-force
    both: for each phase take every OSR-th sample, try it and its negation, and
    see where the known sync word (FSC) shows up. No feedback loop is needed
    because the FSC recurs every batch.

    Timing is chosen PER TRANSMISSION, not once for the whole block. Each time a
    transmitter keys up its symbol clock lands at an arbitrary offset from our
    sample grid, so one phase cannot be right for several transmissions at once;
    a block-wide choice decodes the majority well and the rest half a symbol
    off. So the sync hits from all phases are grouped into transmissions (runs
    with no gap longer than TX_GAP_BITS) and each run is decoded with the phase
    and polarity that found the most sync words inside it.

    `trim_bits` ignores that many bits at the END of the block. The last few
    symbols of any block are unreliable (the filters and the DC estimate run off
    the edge), and a corrupted codeword there can decode as an address or IDLE
    and close a page that is in fact still arriving. A caller that will see the
    same signal again in a later, longer block should trim.

    With `vote`, copies of one message sent to several addresses are used to
    repair each other's weak codewords (vote_copies).

    Returns list of (address, function, text_bytes, sym_pos), or with
    detail=True the page dicts of _scan_pages plus 'nbits' (stream length)."""
    cands = []                                  # (soft stream, FSC hit positions)
    for phase in range(OSR):
        sym = y[phase::OSR]
        for soft in (sym, -sym):               # both FSK polarities
            hits = _fsc_hits((soft > 0).astype(np.uint8))
            if len(hits):
                cands.append((soft, hits))
    recs = []
    if cands:
        nbits = max(0, min(len(soft) for soft, _ in cands) - trim_bits)
        cands = [(soft, hits[hits + CW_BITS <= nbits]) for soft, hits in cands]
        cands = [c for c in cands if len(c[1])]
    if cands:
        allpos = np.sort(np.concatenate([h for _, h in cands]))
        runs = []
        start = prev = int(allpos[0])
        for p in allpos[1:]:
            p = int(p)
            if p - prev > TX_GAP_BITS:
                runs.append((start, prev))
                start = p
            prev = p
        runs.append((start, prev))
        for a, b in runs:
            lo = max(0, a - 2 * CW_BITS)
            hi = min(nbits, b + (BATCH_CWS + 1) * CW_BITS + 2 * CW_BITS)   # through the last batch
            # Most sync words wins. Early in a transmission several phases tie on
            # one sync word each; break the tie by eye opening -- sampled at the
            # symbol centre the signal sits near its full +/- level, sampled
            # near a transition it is small, so the larger mean |sample| is the
            # better-centred phase.
            best = None
            for soft, hits in cands:
                n = int(np.count_nonzero((hits >= a - 8) & (hits <= b + 8)))
                if not n:
                    continue
                key = (n, float(np.mean(np.abs(soft[lo:hi]))))
                if best is None or key > best[0]:
                    best = (key, soft)
            seg = best[1][lo:hi]
            for r in _scan_pages((seg > 0).astype(np.uint8), seg):
                r["pos"] += lo
                r["end"] += lo
                r["nbits"] = nbits
                recs.append(r)
        recs.sort(key=lambda r: r["pos"])
        if vote:
            vote_copies(recs)
    pages = [(r["addr"], r["func"], r["text"], r["pos"]) for r in recs]
    if on_page:
        for p in pages:
            on_page(p)
    return recs if detail else pages


def _scan_pages(bits, soft):
    """Walk the bit stream, lock onto each batch via the FSC, and parse pages.

    This is the protocol state machine. We slide one bit at a time looking for a
    word within 2 errors of the FSC; once found, the 16 codewords of that batch
    sit immediately after it at fixed 32-bit spacing, so we decode them in place
    (no further searching) and jump past the whole batch. Within a batch:
      * an ADDRESS codeword (flag bit = 0) starts a new page -- we flush whatever
        message was in progress, then rebuild the full capcode by appending the
        frame number (the codeword's slot, 0..7) to the 18-bit address, because
        POCSAG drops those 3 low bits (see the wire-format note up top);
      * a MESSAGE codeword (flag bit = 1) contributes 20 payload bits to the
        current page;
      * an IDLE word flushes the current page (end of message);
      * an UNCORRECTABLE codeword inside a message is remembered, and if the
        message then continues its 20 bits are filled in as unknown so the
        characters after the gap stay aligned. (If nothing valid follows, the
        gap was just the end of the transmission and is dropped.)

    `soft` (the signed pre-slice samples) gives Chase its per-bit confidence:
    |soft| is large where the symbol sat far from the decision boundary.

    Returns one dict per page: addr, func, text, pos (bit index of the address
    codeword -- used to de-duplicate the same physical page across windows),
    end (bit index just past its last message codeword), nfail (codewords
    filled in as unknown), closed (True if an IDLE or the next address ended
    it, False if the stream simply ran out) and cws, the message codewords as
    (20-bit payload or -1, quality) pairs, which vote_copies works on."""
    pages = []
    N = len(bits)
    n = 0
    cur = None

    def flush(closed):
        nonlocal cur
        if cur is not None and cur["cws"]:
            text = _text_from_cws(cur["cws"])
            if text:
                pages.append(dict(addr=cur["addr"], func=cur["func"], text=text,
                                  pos=cur["pos"], end=cur["end"],
                                  nfail=cur["nfail"], closed=closed, cws=cur["cws"]))
        cur = None

    while n + CW_BITS <= N:
        w = _word_at(bits, n)
        if _hamming32(w, FSC) <= 2:
            base = n + CW_BITS
            for cw_idx in range(BATCH_CWS):
                p = base + cw_idx * CW_BITS
                if p + CW_BITS > N:
                    break
                raw = _word_at(bits, p)
                mag = np.abs(soft[p:p + CW_BITS]) if p + CW_BITS <= len(soft) else None
                mag32 = mag[::-1] if mag is not None and len(mag) == CW_BITS else None
                word, q = _decode_word_q(raw, mag32)
                if q == Q_FAIL:
                    if cur is not None:
                        cur["pend"] += 1
                    continue
                if word == IDLE:
                    flush(True)
                    continue
                flag = (word >> 31) & 1
                if flag == 0:                       # address codeword
                    flush(True)
                    addr18 = (word >> 13) & 0x3FFFF
                    frame = cw_idx // 2             # 0..7
                    cur = dict(addr=(addr18 << 3) | frame, func=(word >> 11) & 0x3,
                               cws=[], pos=p, end=p + CW_BITS, nfail=0, pend=0)
                elif cur is not None:               # message codeword
                    if cur["pend"]:
                        cur["cws"].extend([(-1, Q_FAIL)] * cur["pend"])
                        cur["nfail"] += cur["pend"]
                        cur["pend"] = 0
                    cur["cws"].append(((word >> 11) & 0xFFFFF, q))   # 20 payload bits + trust
                    cur["end"] = p + CW_BITS
            n = base + BATCH_CWS * CW_BITS
        else:
            n += 1
    flush(False)
    return pages


def _scan_bits(bits, soft):
    """Tuple form of _scan_pages: (address, function, text, sym_pos)."""
    return [(r["addr"], r["func"], r["text"], r["pos"]) for r in _scan_pages(bits, soft)]


def decode_baseband(x, in_rate=IN_RATE_DEFAULT, on_page=None, prefilter=True, detail=False,
                    trim_bits=0, vote=True):
    """Full pipeline from complex baseband to alpha pages: channel filter ->
    FM demod -> resample to OSR/symbol -> DC-block -> phase-search + frame
    parse. Returns list of (address, function, text, sym_pos); with detail=True
    the page dicts of _scan_pages."""
    if prefilter:
        x, in_rate = channel_filter(x, in_rate)
    d = fm_demod(x)
    y = _decimate_to_osr(d, in_rate)
    y = _dc_block(y)
    return decode_demod(y, on_page=on_page, detail=detail, trim_bits=trim_bits, vote=vote)


class POCSAGStream:
    """Feed complex baseband (one carrier @ in_rate, default 250k) in arbitrary
    chunks; emits alpha pages once each via on_page(addr, func, text) or read
    self.pages after flush(). Sibling of the FLEX FLEXStream (in flex_core.py).

    Two passes run over the same buffer:

      * the WINDOW pass (window_s / advance_s) slides a long overlapped window
        and emits pages whose address codeword starts within its first
        `advance` seconds, so each has the whole overlap left to contain its
        message. This is the pass that decides what is recoverable, but a page
        waits up to a full window for it.
      * the optional FAST pass (fast_s / fast_step_s) re-decodes the newest few
        seconds every step and emits a page as soon as it is complete -- ended
        by an IDLE or the next address, or followed by a second of nothing --
        provided every one of its codewords decoded. It is OFF by default
        (fast_s=0) because it costs several times the CPU of the window pass;
        fast_s=6 cuts the delay from tens of seconds to about one.

    Both passes see the same transmission, so emissions are de-duplicated: a
    page is dropped if the same address was already emitted within DEDUP_S
    seconds of air time with the same (or nearly the same) text."""

    DEDUP_S = 1.5         # same address + similar text this close in air time = same page
    SIMILAR = 0.85        # difflib ratio above which two texts are one page
    SILENCE_BITS = 1200   # an open page with this much stream after it is finished
    FAST_GUARD_BITS = 240  # ignore fast-pass pages starting this close to the window start
    FAST_TRIM_BITS = 96    # ...and do not trust this many bits at the window end
    LONGER_BY = 8          # a later decode this much longer than an emitted one replaces it

    def __init__(self, in_rate=IN_RATE_DEFAULT, window_s=30.0, advance_s=25.0,
                 on_page=None, fast_s=0.0, fast_step_s=1.0, prefilter=True):
        self.in_rate = in_rate
        self.window = int(window_s * in_rate)
        self.advance = int(advance_s * in_rate)
        self.advance_syms = int(advance_s * BAUD)   # emit cutoff (symbol units)
        self.fast_window = int(fast_s * in_rate)
        self.fast_step = max(1, int(fast_step_s * in_rate))
        self.fast_pos = 0              # absolute index where the next fast window starts
        self.total = 0                 # absolute count of samples fed
        self.prefilter = prefilter
        self.on_page = on_page
        self.buf = np.empty(0, dtype=np.complex64)
        self._pending = []
        self._pending_len = 0
        self.base = 0                  # absolute input-sample index of buf[0]
        self.pages = []                # (addr, func, text)
        self.n_pages = 0               # running count (self.pages may be drained by the caller)
        self.n_fast = 0                # pages first emitted by the fast pass
        self._recent = collections.deque()   # (air_time_s, addr, text) of emitted pages

    def _is_dup(self, t, addr, text):
        """True if this page was already emitted. A decode that carries clearly
        more of the same message than the copy already emitted (the earlier one
        was cut short) is NOT a duplicate: it goes out too, so content is never
        lost to de-duplication."""
        while self._recent and self._recent[0][0] < t - 120.0:
            self._recent.popleft()
        for t0, a0, x0 in self._recent:
            if a0 != addr or abs(t0 - t) > self.DEDUP_S:
                continue
            if x0 == text:
                return True
            n = min(len(x0), len(text))
            if difflib.SequenceMatcher(None, x0[:n], text[:n]).ratio() >= self.SIMILAR \
                    and len(text) < len(x0) + self.LONGER_BY:
                return True
        return False

    def _emit_one(self, r, s0, fast):
        t = s0 / self.in_rate + r["pos"] / BAUD      # air time of the address codeword
        if self._is_dup(t, r["addr"], r["text"]):
            return
        self._recent.append((t, r["addr"], r["text"]))
        rec = (r["addr"], r["func"], r["text"])
        self.pages.append(rec)
        self.n_pages += 1
        self.n_fast += bool(fast)
        if self.on_page:
            self.on_page(rec)

    def _decode(self, x, trim_bits=0):
        return decode_baseband(x, self.in_rate, prefilter=self.prefilter, detail=True,
                               trim_bits=trim_bits)

    def _emit(self, recs, emit_all, s0):
        for r in recs:
            if not emit_all and r["pos"] >= self.advance_syms:
                continue               # overlap region: the next window emits it
            self._emit_one(r, s0, fast=False)

    def _fast(self):
        """Run the fast pass over every short window that is now complete."""
        if not self.fast_window:
            return
        newest = self.total - self.fast_window
        if self.fast_pos < newest - 8 * self.fast_step:    # fell behind: skip ahead
            self.fast_pos = newest - (newest - self.fast_pos) % self.fast_step
        while self.total >= self.fast_pos + self.fast_window:
            a = self.fast_pos - self.base
            if a >= 0:
                for r in self._decode(self.buf[a:a + self.fast_window], self.FAST_TRIM_BITS):
                    done = r["closed"] or r["nbits"] - r["end"] >= self.SILENCE_BITS
                    edge = r["pos"] < self.FAST_GUARD_BITS and self.fast_pos > 0
                    # Only clean, readable pages go out early. Noise that happens to
                    # contain a sync word decodes to different junk on every pass;
                    # leaving junk to the window pass keeps it to one copy, as before.
                    if done and not edge and r["nfail"] == 0 and is_clean_alpha(r["text"]):
                        self._emit_one(r, self.fast_pos, fast=True)
            self.fast_pos += self.fast_step

    def _merge_pending(self):
        if not self._pending:
            return
        parts = ([self.buf] if len(self.buf) else []) + self._pending
        self.buf = parts[0] if len(parts) == 1 else np.concatenate(parts)
        self._pending = []
        self._pending_len = 0

    def _drain(self, final=False):
        while True:
            have = len(self.buf)
            if not final:
                if have < self.window:
                    return
                self._emit(self._decode(self.buf[:self.window]), False, self.base)
                self.buf = self.buf[self.advance:]
                self.base += self.advance
            else:
                if have <= self.window:    # tail fits one window -> emit all of it
                    if have:
                        self._emit(self._decode(self.buf), True, self.base)
                    self.buf = self.buf[have:]
                    self.base += have
                    return
                self._emit(self._decode(self.buf[:self.window]), False, self.base)
                self.buf = self.buf[self.advance:]
                self.base += self.advance

    def feed(self, samples):
        s = np.asarray(samples, dtype=np.complex64)
        self._pending.append(s)
        self._pending_len += len(s)
        self.total += len(s)
        if self.fast_window and self.total >= self.fast_pos + self.fast_window:
            self._merge_pending()
            self._fast()
        if len(self.buf) + self._pending_len >= self.window:
            self._merge_pending()
            self._drain(final=False)

    def flush(self):
        self._merge_pending()
        self._fast()
        self._drain(final=True)
        return self.pages
