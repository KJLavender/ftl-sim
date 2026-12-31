#!/usr/bin/env python3
"""Turn an LLM request trace into the writes a KV cache sends to its SSD.

Two steps:
  prep   request trace -> compact trace (once per trace)
  run    compact trace -> DRAM + SSD KV cache -> SSD writes in the unified
         ftlsim format, so ftlsim can measure write amplification and wear

Two kinds of cached objects:
  KV      full-attention keys/values of the tokens in a request
  state   linear-attention state, one large object per request (hybrid models);
          a prefix can only be reused where both its KV and a state exist

One simulator page = the KV of 16 tokens, so run ftlsim with the page_size and
ssd_pages that "run" prints.

Trace formats:
  qwen   Qwen-Bailian (github.com/alibaba-edu/qwen-bailian-usagetraces-anon)
  cc     SemiAnalysis Claude Code (huggingface.co/datasets/semianalysisai)

Example:
  python3 tools/kv_trace.py prep qwen qwen_traceA_blksz_16.jsonl a.compact
  python3 tools/kv_trace.py run a.compact --model kimi-k3 -o kv.csv
"""
import argparse
import heapq
import json
import random
import sys
from collections import OrderedDict, deque

CHUNK_TOKENS = 16
# Bytes from the models' public config.json (bfloat16 KV, float32 linear state).
#   qwen3.5-27b: 16 full layers x 4 KV heads x 256 dims; 48 linear layers x 48 x 128 x 128
#   kimi-k3:     24 full layers x (512 + 64) MLA latent;  69 linear layers x 96 x 128 x 128
# state / chunk = 147 and 1016, the ratios the Gandalf paper reports.
MODELS = {
    "qwen3.5-27b": (1048576, 153944064),
    "kimi-k3": (442368, 449372160),
    "dense": (1048576, 0),  # same KV size as qwen3.5-27b, no linear layers
}


# ---- request traces -> (time_s, input block ids, output block ids) ----

class Fresh:
    """Ids for blocks the trace never names."""
    def __init__(self, start):
        self.n = start

    def __call__(self):
        self.n += 1
        return self.n


def output_ids(ids, total, follow, fresh):
    """Blocks a request generates (total = input + output blocks). A later turn
    that extends this request names them; without one they get new ids that
    nobody will ask for again."""
    n = len(ids)
    if total <= n:
        return []
    if follow is not None and len(follow) >= total and follow[:n] == ids:
        return follow[n:total]
    return [fresh() for _ in range(total - n)]


def load_qwen(path, seed):
    """One group of requests; the trace covers its own time span."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    # The same block id can follow different prefixes, but cached KV is only
    # valid for one exact prefix, so number the (prefix, block) pairs instead.
    chain = {}
    child = {}
    for r in rows:
        prev, ids = -1, []
        for b in r["hash_ids"]:
            prev = chain.setdefault((prev, b), len(chain))
            ids.append(prev)
        r["ids"] = ids
        child.setdefault(r["parent_chat_id"], r)
    fresh, group = Fresh(len(chain)), []
    for r in rows:
        # The last input block may be partly filled; a later turn completes it.
        ids = r["ids"][:r["input_length"] // 16]
        c = child.get(r["chat_id"])
        total = (r["input_length"] + r["output_length"]) // 16
        group.append((r["timestamp"], ids, output_ids(ids, total, c and c["ids"], fresh)))
    yield group


def load_cc(path, seed):
    """One group per session (block ids are only meaningful inside a session).
    The trace has no session start times, so sessions start at random times
    spread over one day; the gaps inside a session are the recorded ones."""
    rng = random.Random(seed)
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            start = rng.uniform(0, DAY)
            main = [r for r in s["requests"] if r.get("hash_ids")]
            streams = [main] + [[q for q in r["requests"] if q.get("hash_ids")]
                                for r in s["requests"] if "requests" in r]
            fresh = Fresh(max((max(r["hash_ids"]) for st in streams for r in st), default=0))
            group = []
            for st in streams:
                for r, nxt in zip(st, st[1:] + [None]):
                    ids = r["hash_ids"]
                    total = len(ids) + r["out"] // s["block_size"]
                    group.append((start + r["t"], ids,
                                  output_ids(ids, total, nxt and nxt["hash_ids"], fresh)))
            yield group


DAY = 86400
# loader, tokens per block, trace period in seconds (None = its own time span)
FORMATS = {"qwen": (load_qwen, 16, None), "cc": (load_cc, 64, DAY)}


# ---- compact trace ----

class Segments:
    """Groups blocks that every request uses together. Requests share prefixes,
    so the blocks form a tree; a segment is a stretch without branches or
    request ends. LRU treats the blocks of a segment alike, so caching segments
    instead of blocks gives the same order with far fewer objects."""
    def __init__(self):
        self.seg = {}  # first block id -> (list holding it, offset, length)

    def add(self, seq):
        pos = 0
        while pos < len(seq):
            got = self.seg.get(seq[pos])
            if got is None:
                self.seg[seq[pos]] = (seq, pos, len(seq) - pos)
                return
            ref, off, n = got
            m = min(n, len(seq) - pos)
            if seq[pos + m - 1] != ref[off + m - 1]:
                lo, hi = 1, m - 1  # a prefix of length lo matches, hi + 1 does not
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if seq[pos + mid - 1] == ref[off + mid - 1]:
                        lo = mid
                    else:
                        hi = mid - 1
                m = lo
            if m < n:
                self.seg[seq[pos]] = (ref, off, m)
                self.seg[ref[off + m]] = (ref, off + m, n - m)
            pos += m

    def split(self, seq):
        out, pos = [], 0
        while pos < len(seq):
            out.append(seq[pos])
            pos += self.seg[seq[pos]][2]
        assert pos == len(seq)
        return out


def compact(group, sizes):
    """Requests of one group in terms of segments; appends to the size table."""
    segs = Segments()
    whole = [ids + gen for _, ids, gen in group]
    for (_, ids, gen), full in zip(group, whole):
        segs.add(ids)
        if gen:
            segs.add(full)
    number = {}
    out = []
    for (t, ids, gen), full in zip(group, whole):
        keys = []
        for first in segs.split(full):
            if first not in number:
                number[first] = len(sizes)
                sizes.append(segs.seg[first][2])
            keys.append(number[first])
        n = len(segs.split(ids))
        out.append((t, keys[:n], keys[n:]))
    return out


def prep(fmt, src, dst, seed=1):
    load, block_tokens, period = FORMATS[fmt]
    sizes, reqs = [], []
    for group in load(src, seed):
        reqs += compact(group, sizes)
    if not reqs:
        sys.exit("no requests in " + src)
    reqs.sort(key=lambda r: r[0])
    head = {"requests": len(reqs), "period": period or reqs[-1][0] - reqs[0][0],
            "chunks_per_block": block_tokens // CHUNK_TOKENS, "sizes": sizes}
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(head) + "\n")
        for r in reqs:
            f.write(json.dumps(r) + "\n")


# ---- SSD space management ----

class Emitter:
    """Writes unified CSV lines, joining neighbouring pages into one request.
    After `limit` written pages it only counts."""
    def __init__(self, f, page, limit=float("inf")):
        self.f, self.page, self.limit, self.cur, self.t = f, page, limit, None, 0
        self.pages = {"W": 0, "T": 0}

    def __call__(self, op, start, n):
        if self.pages["W"] >= self.limit:
            self.pages[op] += n
            return
        self.pages[op] += n
        c = self.cur
        if c and c[0] == op and c[1] + c[2] == start and c[3] == self.t:
            c[2] += n
            return
        self.flush()
        self.cur = [op, start, n, self.t]

    def flush(self):
        if self.cur:
            op, start, n, t = self.cur
            self.f.write(f"{t},{op},{start * self.page},{n * self.page}\n")
            self.cur = None


class LruSsd:
    """Evicts the least recently used object; new data goes to the space that
    has been free the longest, split into several extents if needed."""
    def __init__(self, pages, util, trim, emit):
        self.limit, self.trim, self.emit = int(pages * util), trim, emit
        self.free, self.used, self.obj = deque([(0, pages)]), 0, OrderedDict()

    def __contains__(self, key):
        return key in self.obj

    def touch(self, key):
        self.obj.move_to_end(key)

    def put(self, key, size):
        while self.used + size > self.limit:
            _, extents = self.obj.popitem(last=False)
            for start, n in extents:
                self.used -= n
                self.free.append((start, n))
                if self.trim:
                    self.emit("T", start, n)
        extents, need = [], size
        while need:
            start, n = self.free.popleft()
            if n > need:
                self.free.appendleft((start + need, n - need))
                n = need
            extents.append((start, n))
            self.emit("W", start, n)
            need -= n
        self.obj[key] = extents
        self.used += size


class RingSsd:
    """Circular log: writes go round the address space, evicting what they
    overwrite (FIFO). Hits do not extend an object's life."""
    def __init__(self, pages, util, trim, emit):
        self.pages, self.trim, self.emit = int(pages * util), trim, emit
        self.pos, self.log, self.obj = 0, deque(), {}

    def __contains__(self, key):
        return key in self.obj

    def touch(self, key):
        pass

    def _evict_until(self, end):
        while self.log and self.pos <= self.log[0][0] < end:
            start, n, key = self.log.popleft()
            del self.obj[key]
            if self.trim:
                self.emit("T", start, n)

    def put(self, key, size):
        if self.pos + size > self.pages:
            self._evict_until(self.pages)  # an object never wraps around
            self.pos = 0
        self._evict_until(self.pos + size)
        self.emit("W", self.pos, size)
        self.log.append((self.pos, size, key))
        self.obj[key] = self.pos
        self.pos += size


# ---- the two-tier cache ----

def state_key(key):
    return -key - 1


class KvCache:
    """policy "writeback": everything enters DRAM (LRU); what DRAM evicts is
    written to the SSD unless a copy is already there.
    policy "by-type": KV goes straight to the SSD, states stay in DRAM.
    KV objects have keys >= 0 and kv_size(key) pages; states have keys < 0."""
    def __init__(self, ssd, dram_pages, kv_size, state_pages, policy):
        self.ssd, self.dram_pages, self.kv_size = ssd, dram_pages, kv_size
        self.state_pages, self.by_type = state_pages, policy == "by-type"
        self.dram, self.used = OrderedDict(), 0
        self.asked = self.hit = 0  # pages of input KV
        self.written = {"kv": 0, "state": 0}  # pages

    def size(self, key):
        return self.state_pages if key < 0 else self.kv_size(key)

    def cached(self, key):
        return key in self.dram or key in self.ssd

    def to_ssd(self, key):
        if key in self.ssd:
            self.ssd.touch(key)
            return
        size = self.size(key)
        self.ssd.put(key, size)
        self.written["state" if key < 0 else "kv"] += size

    def use(self, key):
        """Read or create an object; it becomes the most recently used."""
        if self.by_type and key >= 0:
            self.to_ssd(key)
            return
        if key in self.dram:
            self.dram.move_to_end(key)
            return
        if key in self.ssd:
            self.ssd.touch(key)
        self.dram[key] = None
        self.used += self.size(key)
        while self.used > self.dram_pages:
            old, _ = self.dram.popitem(last=False)
            self.used -= self.size(old)
            if not self.by_type:
                self.to_ssd(old)

    def request(self, keys, gen):
        n = 0
        while n < len(keys) and self.cached(keys[n]):
            n += 1
        if self.state_pages:
            while n and not self.cached(state_key(keys[n - 1])):
                n -= 1
            if n:
                self.use(state_key(keys[n - 1]))
        self.asked += sum(map(self.kv_size, keys))
        self.hit += sum(map(self.kv_size, keys[:n]))
        # Deepest first, so a prefix outlives what hangs off it.
        for k in reversed(gen):
            self.use(k)
        for k in reversed(keys):
            self.use(k)
        full = gen or keys
        if full and self.state_pages:
            self.use(state_key(full[-1]))


def run(a):
    page, state_bytes = MODELS[a.model]
    with open(a.input, encoding="utf-8") as f:
        head = json.loads(f.readline())
        reqs = [json.loads(line) for line in f]
    sizes = [n * head["chunks_per_block"] for n in head["sizes"]]
    span, period = len(sizes), head["period"]
    ssd_pages = int(a.ssd_gb * 1e9 // page)
    state_pages = -(-state_bytes // page)
    if not 0 < a.util <= 1 or ssd_pages * a.util < max(max(sizes), state_pages):
        sys.exit("the SSD share given to the cache is too small for one object")

    def replay(loop):
        """The trace again, one period later and with new content."""
        shift = loop * span
        for t, keys, gen in reqs:
            if shift:
                keys, gen = [k + shift for k in keys], [k + shift for k in gen]
            yield t + loop * period, loop, keys, gen

    with open(a.output, "w", encoding="utf-8", newline="\n") as f:
        emit = Emitter(f, page, a.emit_drive_writes * ssd_pages if a.emit_drive_writes else float("inf"))
        ssd = (LruSsd if a.evict == "lru" else RingSsd)(ssd_pages, a.util, a.trim, emit)
        cache = KvCache(ssd, int(a.dram_gb * 1e9 // page), lambda k: sizes[k % span],
                        state_pages, a.policy)
        # Long sessions run past the period, so consecutive loops may overlap.
        # Once enough is written, no new loop starts but running ones finish.
        loops, left = 0, 0
        for t, loop, keys, gen in heapq.merge(*map(replay, range(a.max_loops)), key=lambda r: r[:2]):
            if loop >= loops:
                if loops and emit.pages["W"] >= a.drive_writes * ssd_pages:
                    if not left:
                        break
                    continue
                loops, left = loop + 1, left + len(reqs)
            left -= 1
            emit.t = int(t * 1e6)
            cache.request(keys, gen)
        emit.flush()

    days = loops * period / 86400
    print(json.dumps({
        "model": a.model, "policy": a.policy, "evict": a.evict, "util": a.util, "trim": a.trim,
        "page_size": page, "ssd_pages": ssd_pages, "state_pages": state_pages,
        "requests": len(reqs), "loops": loops, "days": round(days, 5),
        "miss_ratio": round(1 - cache.hit / max(1, cache.asked), 4),
        "kv_tb": round(cache.written["kv"] * page / 1e12, 3),
        "state_tb": round(cache.written["state"] * page / 1e12, 3),
        "drive_writes": round(emit.pages["W"] / ssd_pages, 2),
        "drive_writes_per_day": round(emit.pages["W"] / ssd_pages / days, 2),
    }))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep", help="request trace -> compact trace")
    p.add_argument("format", choices=FORMATS)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--seed", type=int, default=1, help="cc: random session start times")
    r = sub.add_parser("run", help="compact trace -> SSD writes")
    r.add_argument("input")
    r.add_argument("-o", "--output", required=True)
    r.add_argument("--model", choices=MODELS, default="kimi-k3")
    r.add_argument("--ssd-gb", type=float, default=1000)
    r.add_argument("--dram-gb", type=float, default=100)
    r.add_argument("--evict", choices=["lru", "ring"], default="lru")
    r.add_argument("--policy", choices=["writeback", "by-type"], default="writeback")
    r.add_argument("--util", type=float, default=1.0,
                   help="fraction of the SSD the cache may fill (default 1.0)")
    r.add_argument("--trim", action="store_true", help="TRIM objects when they are evicted")
    r.add_argument("--drive-writes", type=float, default=0,
                   help="replay the trace (with new content each time) until this many "
                        "drive capacities are written; 0 = once")
    r.add_argument("--emit-drive-writes", type=float, default=0,
                   help="stop writing the output file after this many drive capacities; the "
                        "printed totals still cover everything (0 = no limit)")
    r.add_argument("--max-loops", type=int, default=50)
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.format, a.input, a.output, a.seed)
    else:
        run(a)


if __name__ == "__main__":
    main()
