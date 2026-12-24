"""FLEX pager message tail web server.

Tails /var/log/flex/*.log (written by the receivers), post-processes the
raw ALN decodes, and streams clean messages to browsers over a WebSocket. The
displayed text is ONLY the human message body — no capcode/phone, frame, baud,
or fragment metadata is ever sent to the client.

Post-processing (server-side, using metadata that is NOT exposed to the page):
  * De-duplication: identical (carrier, body) seen again within DEDUP_WINDOW is
    suppressed. Kills network retransmits AND the dispatch broadcast that sends
    the same text to many unit RICs at once. The capcode is used only as a
    fragment-stitch key and is never sent to clients.
  * Fragment stitching: multimon-ng tags each ALN line with K/F/C
    (K = complete; F = fragment, needs continuation; C = continuation of a
    fragment). An F line opens a per-capcode buffer; subsequent C lines for that
    capcode are concatenated; the joined message is emitted once a K/F arrives
    for the capcode or STITCH_TIMEOUT elapses.

URL:  http://<host>:8091/
"""
import asyncio
import difflib
import glob
import json
import os
import re
import time
from collections import deque, Counter
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

# ---- Config ----
LOG_GLOB = os.environ.get("FLEX_LOG_GLOB", "/var/log/flex/*.log")
STATIC_DIR = Path("/usr/local/share/flex-tail")
TEMPLATES_PATH = "/var/lib/flex-classifier/templates.json"
RING_LEN = 300           # messages kept in memory for initial page load
POLL_INTERVAL = 0.5      # seconds between file polls
SEED_TAIL_BYTES = 16000  # how much of each log's tail to replay on startup
DEDUP_WINDOW = 180.0     # seconds an identical (carrier, body) is suppressed
STITCH_TIMEOUT = 8.0     # seconds to wait for continuation fragments
COALESCE_SECS = 4.0      # hold a new page this long to gather garbled retransmits
FUZZY_RATIO = 0.85       # SequenceMatcher ratio at/above which two bodies are the
                         # same transmission (a retransmit FEC-garbled differently)

# Messages whose body contains any of these (case-insensitive) are dropped
# entirely — automated test/heartbeat pages with no human value.
DROP_SUBSTRINGS = ("test page",)

# Carriers excluded from the feed (none by default). 929662500 was assumed to be
# a test transmitter, but the band census found it carries live traffic.
SKIP_CARRIERS = set()

# Map carrier center freq (Hz, = log filename) to the paging network name.
CARRIER_NAME = {
    "929587500": "Spok",
    "929612500": "Spok",
    "929662500": "Spok",
    "929937500": "AmerMsg",
    "931062500": "AmerMsg",
    "931212500": "Spok",
    "931862500": "Spok",
    "931937500": "SkyTel",
    "152007500": "SNO911",     # VHF POCSAG fire/EMS dispatch (SNOCO simulcast)
    "453900000": "Alarm-70cm", # UHF POCSAG fire-alarm paging
}

# ---- State ----
ring: deque = deque(maxlen=RING_LEN)
clients: set[WebSocket] = set()
clients_lock = asyncio.Lock()
stats = {"emitted": 0, "deduped": 0, "stitched": 0, "dropped": 0}
recipients: Counter = Counter()   # capcode -> volume (recipient grouping)
rcpt_sample: dict = {}            # capcode -> a representative readable body
TEMPLATES: list = []             # canonical boilerplate phrases (longest-first)

app = FastAPI(title="FLEX Pager Feed")

_TS = re.compile(r"^(\S+)\s+(.*)$")


def parse_line(line: str):
    """Return (carrier-agnostic) record dict for an ALN line, or None.
    Keeps capcode + fragment flag for server-side processing (never displayed)."""
    m = _TS.match(line)
    if not m:
        return None
    ts, rest = m.group(1), m.group(2)
    if rest.startswith("FLEX_NEXT|"):
        p = rest.split("|")
        if len(p) < 8 or p[6] != "ALN":
            return None
        freq = p[1]
        capcode = p[3]
        fragmark = p[7]
        flag = fragmark[-1] if fragmark and fragmark[-1] in "KFC" else "K"
        body = "|".join(p[8:]) if len(p) > 8 else ""
    elif rest.startswith("FLEX|"):
        # Legacy format has no fragment field -> always complete.
        p = rest.split("|")
        if len(p) < 6 or p[5] != "ALN":
            return None
        freq = p[1]
        capcode = p[4]
        flag = "K"
        body = "|".join(p[6:]) if len(p) > 6 else ""
    else:
        return None
    # escaped control chars -> space, then collapse whitespace runs to one space
    # and trim the ends, so multi-line / padded pages render as one clean line
    body = body.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ")
    body = " ".join(body.split())
    if not body:
        return None
    return {"ts": ts, "freq": freq, "capcode": capcode, "flag": flag, "body": body}


_B64_CHARS = set(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")


_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]{2,}@[A-Za-z0-9-]{2,}\.[A-Za-z]{2,}")
_URL_RE = re.compile(
    r"https?://|www\.[A-Za-z0-9-]+\.[A-Za-z]{2,}|[A-Za-z0-9-]+\.[A-Za-z]{2,}/")


def _is_url_or_email(tok: str) -> bool:
    # Require a real email/URL shape (word@word.tld, scheme, or host/path).
    # A bare '@' or '.' from FEC garble must NOT count, or it falsely exempts
    # blobs like '@.2A70...' that happen to carry a stray '@'.
    return bool(_EMAIL_RE.search(tok) or _URL_RE.search(tok))


def looks_encoded(body: str) -> bool:
    """True if the body looks like a base64/encrypted blob rather than human
    text. The reliable tell is a long unbroken run with no spaces — real pages
    have words, punctuation, and whitespace. Bit-errors can sprinkle non-base64
    symbols into the blob, so we key on run length rather than exact charset,
    while exempting URLs/emails (which are legitimately long and space-free).
    A real email/URL anywhere in the body (not just the longest token) means
    it's a structured message — e.g. fab alarm pages whose long token is a
    machine ID sitting next to a clean 'alarms@example.net'."""
    b = body.replace("\\n", " ").replace("\\r", " ").replace("\\t", " ").strip()
    if not b:
        return False
    tokens = b.split()
    if any(_is_url_or_email(t) for t in tokens):
        return False
    longest = max(tokens, key=len)
    # A long unbroken run is almost never natural language.
    if len(longest) >= 24:
        return True
    # Shorter single-token bodies that are nearly pure base64 alphabet.
    nospace = b.replace(" ", "")
    if len(tokens) <= 1 and len(nospace) >= 20:
        b64 = sum(1 for c in nospace if c in _B64_CHARS)
        if b64 / len(nospace) >= 0.90:
            return True
    return False


def _quality(body: str) -> tuple:
    """Sort key for picking the least-garbled of several near-identical retransmits
    (smaller is better). FEC garble corrupts letters into digits/symbols
    ('Response'->'Reb6nnse', 'Problem'->'PrK`lem'); the structural non-alpha
    (codes, addresses, punctuation) is identical across true variants, so the
    garbled copy carries MORE non-alpha characters. Tiebreak: prefer the longer
    (more complete) body."""
    non_alpha = sum(1 for c in body if not c.isalpha())
    return (non_alpha, -len(body))


def is_readable(body: str) -> bool:
    """Heuristic: genuine human text vs. encrypted/base64 page or FEC junk."""
    b = body.replace("\\t", " ").replace("\\n", " ").replace("\\r", " ")
    if len(b.strip()) < 3:
        return False
    if looks_encoded(body):
        return False
    printable = sum(1 for c in b if 32 <= ord(c) < 127)
    if printable / len(b) < 0.85:
        return False
    if sum(1 for c in b if c.isalpha()) < 3:
        return False
    return bool(re.search(r"[A-Za-z]{3,}", b))


def load_templates():
    global TEMPLATES
    try:
        TEMPLATES = sorted(json.load(open(TEMPLATES_PATH)), key=len, reverse=True)
    except Exception:
        TEMPLATES = []


def _align(ref, copy):
    """Map each copy char onto reference positions via difflib opcodes, so a copy
    shifted by an insertion/deletion still lines up. Returns list len(ref); each
    entry is the copy's char at that ref position, or None where it has no match."""
    out = [None] * len(ref)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ref, copy).get_opcodes():
        if tag in ("equal", "replace"):
            for k in range(min(i2 - i1, j2 - j1)):
                out[i1 + k] = copy[j1 + k]
    return out


def vote(copies):
    """Per-position majority across retransmit copies ALIGNED to the cleanest copy
    (handles shifted copies via difflib opcodes, not just equal-length ones). Only
    copies >=0.8 similar to the reference contribute; ties break toward the
    alphabetic char (FEC garble injects symbols/digits). Needs >=2 aligned copies."""
    if len(copies) <= 1:
        return copies[0] if copies else ""
    ref = min(copies, key=lambda b: sum(1 for c in b if not c.isalpha()))
    aligns = [list(ref)]
    for c in copies:
        if c is ref:
            continue
        if difflib.SequenceMatcher(None, ref, c).ratio() >= 0.8:
            aligns.append(_align(ref, c))
    if len(aligns) < 2:
        return ref
    out = []
    for i in range(len(ref)):
        cand = [a[i] for a in aligns if a[i] is not None]
        v = Counter(cand) if cand else None
        out.append(max(v.items(), key=lambda kv: (kv[1], kv[0].isalpha()))[0]
                   if v else ref[i])
    return "".join(out)


def snap(body):
    """Restore known boilerplate phrases (callers gate OUT medical). Conservative:
    only replaces a span that closely matches a template AND shares an exact 5-char
    run with it, so it can't fabricate payload — it only repairs machine boilerplate."""
    if not TEMPLATES or len(body) < 14:
        return body
    best = None                            # (ratio, pos, template)
    for a in TEMPLATES:
        la = len(a)
        if la < 14 or la > len(body) + 4 or a in body:
            continue
        if not any(a[j:j + 5] in body for j in range(0, la - 5, 5)):
            continue                       # cheap prefilter: a clean 5-char run survives
        for i in range(0, len(body) - la + 5):
            r = difflib.SequenceMatcher(None, body[i:i + la], a).ratio()
            if best is None or r > best[0]:
                best = (r, i, a)
    if best and best[0] >= 0.86:           # high bar: only a near-exact garbled match
        _, i, a = best
        return body[:i] + a + body[i + len(a):]
    return body


_VOWEL = set("aeiouAEIOU")


def _words(b):
    """Count real-word-looking tokens (>=3 letters, a vowel, not random FEC case)."""
    n = 0
    for t in b.split():
        L = [c for c in t if c.isalpha()]
        if (len(L) >= 3 and any(c in _VOWEL for c in L) and
                (t.islower() or t.isupper() or t.istitle() or
                 sum(1 for a, c in zip(L, L[1:]) if a.islower() != c.islower()) < 2)):
            n += 1
    return n


def _nonalpha(b):
    return sum(1 for c in b if not (c.isalpha() or c == " "))


def restore(best, copies, category):
    """Retransmit-vote (all) + template-snap (non-medical), but ONLY accept the
    result if it strictly does not worsen the message (>= real words AND <= garble
    chars). Otherwise return the cleanest original copy. Can only help or no-op."""
    cand = vote(copies or [best])
    if not category.startswith("med-"):
        cand = snap(cand)
    if cand != best and _words(cand) >= _words(best) and _nonalpha(cand) <= _nonalpha(best):
        return cand
    return best


class Processor:
    """Dedup + fragment-stitch pipeline. Calls emit_cb(msg_dict) for each
    finished message. Capcode is used only as a key; never placed in msg_dict."""

    def __init__(self, emit_cb):
        self.emit_cb = emit_cb
        self.pending: dict[str, dict] = {}   # capcode -> {parts, ts, carrier, deadline}
        self.seen: dict[tuple, float] = {}   # (carrier, body) -> expiry  (exact fast path)
        self.groups: list[dict] = []         # fuzzy coalesce groups (near-dup retransmits)

    def _match_group(self, carrier, body, now):
        """A still-live coalesce group on this carrier whose body is the same
        transmission as `body` (fuzzy), or None."""
        for g in self.groups:
            if g["carrier"] != carrier or g["expiry"] <= now:
                continue
            a = g["body"]
            if min(len(a), len(body)) / max(len(a), len(body), 1) < 0.7:
                continue                                  # length prefilter
            if difflib.SequenceMatcher(None, a, body).ratio() >= FUZZY_RATIO:
                return g
        return None

    def _emit(self, capcode, ts, carrier, body, now, stitched, category="?"):
        body = body.strip()
        if not body:
            return
        low = body.lower()
        if any(s in low for s in DROP_SUBSTRINGS):
            stats["dropped"] += 1
            return
        # Exact dedup on (carrier, body) -- fast path. Keyed on carrier not capcode
        # because dispatch blasts the same text to many unit RICs at once.
        key = (carrier, body)
        if self.seen.get(key, 0) > now:
            self.seen[key] = now + DEDUP_WINDOW
            stats["deduped"] += 1
            return
        self.seen[key] = now + DEDUP_WINDOW
        # Fuzzy coalesce: the same page is retransmitted and FEC garbles a few
        # characters differently each time. Group near-identical bodies and emit
        # only the least-garbled (fewest non-alpha) variant, once.
        g = self._match_group(carrier, body, now)
        cand = _quality(body)
        if g is not None:
            stats["deduped"] += 1
            g["expiry"] = now + DEDUP_WINDOW
            g["copies"].append(body)                     # gather for retransmit voting
            if not g["emitted"] and cand < g["score"]:   # cleaner -> hold this one
                g.update(body=body, ts=ts, stitched=stitched, score=cand)
            return
        self.groups.append(dict(carrier=carrier, category=category, rcpt=capcode, body=body,
                                copies=[body], ts=ts, stitched=stitched, score=cand,
                                deadline=now + COALESCE_SECS, expiry=now + DEDUP_WINDOW,
                                emitted=False))

    def _emit_group(self, g):
        stats["emitted"] += 1
        if g["stitched"]:
            stats["stitched"] += 1
        rcpt = str(g.get("rcpt", ""))
        cat = g.get("category", "?")
        best = g["body"]                                  # least-garbled single copy
        fixed = restore(best, g.get("copies", [best]), cat)  # vote+snap, safety-gated
        corrected = fixed != best
        msg = {
            "ts": g["ts"],
            "net": CARRIER_NAME.get(g["carrier"], g["carrier"]),
            "category": cat,
            "rcpt": rcpt,
            "body": fixed,
            "orig": best if corrected else "",
            "corrected": corrected,
            "readable": is_readable(fixed),
            "stitched": g["stitched"],
        }
        if rcpt and rcpt not in ("0", "101"):   # 0 = legacy, 101 = broadcast/system addr
            recipients[rcpt] += 1
            if is_readable(fixed):
                rcpt_sample[rcpt] = fixed[:80]
        ring.append(msg)
        self.emit_cb(msg)

    def _flush(self, capcode, now):
        p = self.pending.pop(capcode, None)
        if p:
            self._emit(capcode, p["ts"], p["carrier"], "".join(p["parts"]),
                       now, len(p["parts"]) > 1, p.get("category", "?"))

    def feed(self, rec, carrier, now):
        cap, flag, body, ts = rec["capcode"], rec["flag"], rec["body"], rec["ts"]
        category = rec.get("category", carrier)
        if flag == "F":
            self._flush(cap, now)  # close any prior open fragment first
            self.pending[cap] = {"parts": [body], "ts": ts, "carrier": carrier,
                                  "category": category, "deadline": now + STITCH_TIMEOUT}
        elif flag == "C":
            p = self.pending.get(cap)
            if p:
                p["parts"].append(body)
                p["deadline"] = now + STITCH_TIMEOUT
            else:
                # Orphan continuation (missed the F) -> emit standalone.
                self._emit(cap, ts, carrier, body, now, False, category)
        else:  # "K" -> complete standalone
            self._flush(cap, now)
            self._emit(cap, ts, carrier, body, now, False, category)

    def tick(self, now):
        for cap in [c for c, p in self.pending.items() if p["deadline"] <= now]:
            self._flush(cap, now)
        # Emit coalesce groups whose hold window elapsed (best variant chosen),
        # then drop groups past their dedup window.
        for g in self.groups:
            if not g["emitted"] and g["deadline"] <= now:
                self._emit_group(g)
                g["emitted"] = True
        self.groups = [g for g in self.groups if g["expiry"] > now]
        if len(self.seen) > 4000:
            self.seen = {k: e for k, e in self.seen.items() if e > now}


async def _broadcast(msg: dict):
    data = json.dumps(msg)
    dead = []
    async with clients_lock:
        for ws in clients:
            try:
                await ws.send_text(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)


def _broadcast_soon(msg: dict):
    asyncio.create_task(_broadcast(msg))


# Live processor emits straight to websockets.
processor = Processor(_broadcast_soon)


def seed_ring():
    """Populate the ring from the tail of each log (post-processed) so a freshly
    opened page isn't blank. Uses a throwaway processor that only fills the ring."""
    seed_proc = Processor(lambda m: None)  # ring is filled inside _emit
    records = []
    for path in glob.glob(LOG_GLOB):
        category = os.path.basename(path)[:-4]
        try:
            size = os.path.getsize(path)
            with open(path, "r", errors="replace") as f:
                if size > SEED_TAIL_BYTES:
                    f.seek(size - SEED_TAIL_BYTES)
                    f.readline()
                for line in f:
                    rec = parse_line(line)
                    if rec:
                        rec["category"] = category
                        records.append((rec, rec["freq"]))
        except OSError:
            continue
    records.sort(key=lambda rc: rc[0]["ts"])
    now = time.time()
    for rec, carrier in records:
        seed_proc.feed(rec, carrier, now)
    seed_proc.tick(now + STITCH_TIMEOUT + 1)  # flush trailing fragments


async def tailer():
    offsets = {p: os.path.getsize(p) for p in glob.glob(LOG_GLOB)
               if os.path.exists(p)}
    while True:
        await asyncio.sleep(POLL_INTERVAL)
        now = time.time()
        for path in glob.glob(LOG_GLOB):
            category = os.path.basename(path)[:-4]
            try:
                size = os.path.getsize(path)
            except OSError:
                continue
            last = offsets.get(path, 0)
            if size < last:        # logrotate copytruncate -> start over
                last = 0
            if size == last:
                continue
            try:
                with open(path, "r", errors="replace") as f:
                    f.seek(last)
                    chunk = f.read()
                    offsets[path] = f.tell()
            except OSError:
                continue
            for line in chunk.splitlines():
                rec = parse_line(line)
                if rec:
                    rec["category"] = category
                    processor.feed(rec, rec["freq"], now)
        processor.tick(now)


@app.on_event("startup")
async def startup():
    load_templates()
    seed_ring()
    asyncio.create_task(tailer())


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "flex.html")


@app.get("/recent")
async def recent():
    return list(ring)


@app.get("/stats")
async def get_stats():
    return {**stats, "ring": len(ring), "pending": len(processor.pending),
            "clients": len(clients), "recipients": len(recipients)}


@app.get("/recipients")
async def get_recipients():
    """Top recipients by page volume — surfaces single-person email pagers etc."""
    return [{"rcpt": r, "count": c, "sample": rcpt_sample.get(r, "")}
            for r, c in recipients.most_common(60)]


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    async with clients_lock:
        clients.add(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        async with clients_lock:
            clients.discard(ws)
