#!/usr/bin/env python3
"""Tests for tools/kv_trace.py: every write lands where it should, cached
objects never overlap, and the cache makes the expected decisions."""
import argparse
import contextlib
import io
import json
import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import kv_trace as kt  # noqa: E402


def replay(csv, page):
    """Pages -> sequence number of their last write; checks TRIM and bounds."""
    ops = []
    for line in csv.splitlines():
        _, op, off, size = line.split(",")
        ops.append((op, int(off) // page, int(size) // page))
    return ops


class SsdTest(unittest.TestCase):
    def churn(self, cls, util, trim):
        pages, out = 500, io.StringIO()
        emit = kt.Emitter(out, 1)
        ssd = cls(pages, util, trim, emit)
        rng = random.Random(1)
        total = 0
        for key in range(3000):
            size = 40 if rng.random() < 0.2 else 1
            ssd.put(key, size)
            total += size
            if key % 3 == 0 and key in ssd:
                ssd.touch(key)
            if key % 50 == 0:
                self.check_layout(ssd, pages, util)
        emit.flush()
        ops = replay(out.getvalue(), 1)
        self.assertEqual(sum(n for op, _, n in ops if op == "W"), total)
        self.assertTrue(all(s >= 0 and s + n <= pages for _, s, n in ops))
        live = set()
        for op, s, n in ops:
            span = set(range(s, s + n))
            if op == "T":
                self.assertTrue(span <= live)  # only written space is trimmed
                live -= span
            else:
                if trim:
                    self.assertFalse(span & live)  # evicted space was trimmed first
                live |= span
        if trim:
            self.assertLessEqual(len(live), pages * util)

    def check_layout(self, ssd, pages, util):
        seen = set()
        extents = ([e for x in ssd.obj.values() for e in x] if isinstance(ssd, kt.LruSsd)
                   else [(s, n) for s, n, _ in ssd.log])
        for s, n in extents:
            span = set(range(s, s + n))
            self.assertFalse(span & seen)
            seen |= span
        self.assertLessEqual(len(seen), pages * util)
        if isinstance(ssd, kt.LruSsd):
            free = sum(n for _, n in ssd.free)
            self.assertEqual(free + len(seen), pages)

    def test_churn(self):
        for cls in (kt.LruSsd, kt.RingSsd):
            for util in (1.0, 0.8):
                for trim in (False, True):
                    with self.subTest(cls=cls.__name__, util=util, trim=trim):
                        self.churn(cls, util, trim)

    def test_lru_keeps_touched_ring_does_not(self):
        for cls, kept in ((kt.LruSsd, True), (kt.RingSsd, False)):
            ssd = cls(3, 1.0, False, kt.Emitter(io.StringIO(), 1))
            for k in (1, 2, 3):
                ssd.put(k, 1)
            ssd.touch(1)
            ssd.put(4, 1)
            self.assertEqual(1 in ssd, kept)


class CacheTest(unittest.TestCase):
    def cache(self, state_pages, policy="writeback", dram=100, ssd=1000):
        s = kt.LruSsd(ssd, 1.0, False, kt.Emitter(io.StringIO(), 1))
        return kt.KvCache(s, dram, lambda k: 1, state_pages, policy)

    def test_dense_hits_any_shared_prefix(self):
        c = self.cache(0)
        c.request([1, 2, 3], [4])
        c.request([1, 2, 9], [])
        self.assertEqual(c.hit, 2)

    def test_hybrid_needs_a_state_at_the_boundary(self):
        c = self.cache(10)
        c.request([1, 2, 3], [4])
        c.request([1, 2, 9], [])  # shares KV, but no state after block 2
        self.assertEqual(c.hit, 0)
        c.request([1, 2, 3, 4, 5], [])  # next turn: state after block 4
        self.assertEqual(c.hit, 4)

    def test_write_back_only_on_dram_eviction_and_once(self):
        c = self.cache(0, dram=4)
        c.request([1, 2, 3, 4], [])
        self.assertEqual(c.written["kv"], 0)
        c.request([5, 6, 7, 8], [])
        self.assertEqual(c.written["kv"], 4)
        c.request([1, 2, 3, 4], [])  # read back; 5..8 leave DRAM
        c.request([5, 6, 7, 8], [])  # 1..4 leave again, copies still on the SSD
        self.assertEqual(c.written["kv"], 8)

    def test_by_type_never_writes_states(self):
        c = self.cache(10, policy="by-type", dram=20)
        for i in range(0, 50, 5):
            c.request(list(range(i, i + 5)), [])
        self.assertEqual(c.written, {"kv": 50, "state": 0})
        self.assertLessEqual(c.used, 20)


class LoaderTest(unittest.TestCase):
    def test_output_blocks_take_the_next_turns_ids(self):
        fresh = kt.Fresh(1000)
        self.assertEqual(kt.output_ids([1, 2], 4, [1, 2, 3, 4, 5], fresh), [3, 4])
        self.assertEqual(kt.output_ids([1, 2], 4, [1, 9, 3, 4, 5], fresh), [1001, 1002])
        self.assertEqual(kt.output_ids([1, 2], 4, None, fresh), [1003, 1004])
        self.assertEqual(kt.output_ids([1, 2], 2, None, fresh), [])

    def test_same_block_after_another_prefix_is_not_a_hit(self):
        rows = [dict(chat_id=0, parent_chat_id=-1, timestamp=0, input_length=32, output_length=0,
                     hash_ids=[7, 8]),
                dict(chat_id=1, parent_chat_id=-1, timestamp=1, input_length=32, output_length=0,
                     hash_ids=[9, 8])]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.jsonl")
            with open(path, "w") as f:
                f.write("\n".join(map(json.dumps, rows)))
            (_, a, _), (_, b, _) = next(kt.load_qwen(path, 1))
        self.assertNotEqual(a[1], b[1])


class CompactTest(unittest.TestCase):
    def random_group(self, seed):
        """Requests that extend or branch off earlier ones, with chained ids."""
        rng, chain, group, seqs = random.Random(seed), {}, [], [[]]
        for t in range(120):
            raw = list(rng.choice(seqs))
            raw = raw[:rng.randint(0, len(raw))] if rng.random() < 0.3 else raw
            raw += [rng.randint(0, 3) for _ in range(rng.randint(1, 9))]
            seqs.append(raw)
            prev, ids = -1, []
            for b in raw:
                prev = chain.setdefault((prev, b), len(chain))
                ids.append(prev)
            cut = rng.randint(1, len(ids))
            group.append((t, ids[:cut], ids[cut:]))
        return group

    def test_segments_cover_the_same_blocks(self):
        for seed in range(20):
            group, sizes = self.random_group(seed), []
            out = kt.compact(group, sizes)
            for (_, ids, gen), (_, keys, more) in zip(group, out):
                self.assertEqual(sum(sizes[k] for k in keys), len(ids))
                self.assertEqual(sum(sizes[k] for k in more), len(gen))
            blocks = {b for _, i, g in group for b in i + g}
            self.assertEqual(sum(sizes), len(blocks))

    def test_same_hits_and_writes_as_block_by_block(self):
        # With room for everything on the SSD, segments and blocks must agree
        # exactly on hits, for dense and hybrid models.
        for seed in range(20):
            for state in (0, 5):
                group, sizes = self.random_group(seed), []
                small = kt.compact(group, sizes)
                res = []
                for reqs, size in ((group, lambda k: 1), (small, lambda k: sizes[k])):
                    s = kt.LruSsd(10**6, 1.0, False, kt.Emitter(io.StringIO(), 1))
                    c = kt.KvCache(s, 60, size, state, "writeback")
                    for _, ids, gen in reqs:
                        c.request(ids, gen)
                    res.append((c.asked, c.hit))
                self.assertEqual(res[0], res[1])


class RunTest(unittest.TestCase):
    def test_overlapping_loops_stop_once_enough_is_written(self):
        # Two sessions, one running 3 periods past the end of its loop.
        page, _ = kt.MODELS["dense"]
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, "a"), os.path.join(d, "b")
            with open(src, "w") as f:
                f.write(json.dumps({"requests": 3, "period": 10, "chunks_per_block": 1,
                                    "sizes": [40, 40, 40]}) + "\n")
                for r in ([0, [0], []], [5, [1], []], [35, [2], []]):
                    f.write(json.dumps(r) + "\n")
            for target, loops in ((0, 1), (0.7, 1), (3, 3)):
                a = argparse.Namespace(
                    input=src, output=dst, model="dense", ssd_gb=100 * page / 1e9, dram_gb=0,
                    evict="lru", policy="writeback", util=1.0, trim=False, drive_writes=target,
                    emit_drive_writes=1, max_loops=20)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    kt.run(a)
                r = json.loads(out.getvalue())
                with self.subTest(target=target):
                    self.assertGreaterEqual(r["loops"], loops)
                    self.assertAlmostEqual(r["drive_writes"], r["loops"] * 1.2)  # whole loops
                    self.assertGreaterEqual(r["drive_writes"], target)
                    self.assertLess(r["loops"], 6)
                    with open(dst) as f:
                        pages = sum(int(x.split(",")[3]) for x in f) // page
                    self.assertLess(pages, 100 + 40)  # stops at the emit limit


if __name__ == "__main__":
    unittest.main()
