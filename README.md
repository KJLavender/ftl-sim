# ftlsim — SSD FTL Simulator

**English** | [繁體中文](README.zh-TW.md)

An SSD can't overwrite data in place. To update a page it writes the new copy
somewhere else, and later it has to clean up: pick a block, copy the pages that
are still valid to a new place, and erase the block. Those extra copies are
called write amplification. The part of the SSD firmware that does all this is
the FTL (Flash Translation Layer).

ftlsim is a small FTL written from scratch in C++. You feed it a list of disk
writes (made up, or recorded from real servers), and it tells you how much
extra writing the drive had to do. I use it to compare cleanup strategies, and
to test whether a small machine-learning model can sort hot and cold data
better than a hand-written rule.

A longer write-up of the results (in Traditional Chinese): [docs/article.zh-TW.md](docs/article.zh-TW.md).

## A few terms

- **WAF** (write amplification factor): data written to flash ÷ data the computer asked to write. 1.0 is perfect; 2.0 means every write cost two.
- **GC** (garbage collection): the cleanup step above. `greedy` cleans the block with the fewest valid pages. `cost-benefit` also prefers blocks whose data is old.
- **OP** (over-provisioning): spare space the user can't see. More spare space means GC finds emptier blocks, so WAF drops.
- **Hot/cold separation**: data that gets rewritten soon (hot) and data that sits for a long time (cold) are written into different blocks. Then a block tends to empty out all at once, and GC has less to copy.

## What it can do

- Page-level mapping, TRIM, three GC policies (`greedy`, `cost-benefit`, `fifo`).
- Data placement (where each write goes): no separation, write-count rule, [SepBIT](https://www.usenix.org/conference/fast22/presentation/wang) (a published rule-based method used in production at Alibaba), an "oracle" that knows the future (upper bound), NVMe FDP host hints (with an optional check that drops bad hints), and a decision-tree predictor.
- Wear leveling (keeping erase counts even across blocks): dynamic and static.
- A DRAM-less mode that caches only part of the mapping table and counts the extra map reads and writes.
- Host write latency under GC, with burst or paced GC.
- Power-loss recovery: rebuilds the mapping table from checkpoints plus the
  per-page spare area (OOB), and checks the result against the real table.
- Synthetic workloads (sequential, uniform random, 80/20, Zipf, and JESD219, the standard SSD endurance test) and real block traces (MSR Cambridge, Alibaba, Tencent).
- SSD writes of an LLM KV cache, generated from public request traces.
- A shadow copy that checks every read returns the latest data, so a bug can't hide behind plausible numbers.

## Build and run

Needs `g++` (C++17) and `make`. I develop on WSL2 Ubuntu.

```bash
make            # builds build/ftlsim and build/test_ftl
make test       # correctness tests
./build/ftlsim --workload=zipf --gc=greedy --placement=sepbit --op=0.14
./build/ftlsim --help
```

The output is one JSON object: WAF, number of GC runs, erase-count spread, and so on.

A run first fills the whole drive once, then writes `--warmup` × capacity
(not measured), then `--writes` × capacity (measured). The whole run is
recorded first and replayed, so every placement method sees exactly the same
writes.

### Real traces

Traces from SNIA IOTTA have to be downloaded by hand in a browser (the site
blocks scripts). Put the MSR Cambridge `.tar` files in `trace/`, then:

```bash
bash scripts/prep_msr.sh trace     # unpack and convert 12 volumes
python3 scripts/experiment.py --grid trace --traces trace/unified/*.csv --out results/msr_grid.csv
```

Other formats: `python3 tools/convert_trace.py {msr|alibaba|tencent} <file> -o out.csv`,
then `./build/ftlsim --trace=out.csv --size-to-trace`.

### Figures

```bash
bash scripts/figure_data.sh     # runs the experiments behind the figures
bash scripts/ml_cost.sh && bash scripts/ml_online.sh   # data for ml.png (needs the MSR traces)
uv run scripts/plots.py         # writes docs/figures/*.png
```

### Machine-learning predictor

```bash
bash scripts/ml_pipeline.sh zipf 0.14     # synthetic: train on one run, test on another
bash scripts/ml_traces.sh trace/unified "hm_0 proj_0" "mds_0 ts_0" 0.07   # train on some volumes, test on others
```

Training runs in Python with scikit-learn through [uv](https://docs.astral.sh/uv/).
The tree is saved as a plain node table (about 1.2 KB for 123 nodes) that the
C++ side loads. The features it uses need 2 bytes of memory per logical page.

## Is the simulator right?

- Rewriting the drive sequentially gives WAF exactly 1.00000 with every GC policy.
- For FIFO cleanup with uniform random writes there's a known formula (Desnoyers, SYSTOR'12). From 5% to 40% OP the simulator stays within 0.1–0.5% of it.
- The shadow copy check passes in the tests for every GC policy, every placement method, and both kinds of wear leveling.

![Simulator vs. formula](docs/figures/validation.png)

## Results

### Real servers (MSR Cambridge, 12 volumes)

Average WAF across 12 volumes. Lower is better.

| GC, spare space | no separation | write-count rule | SepBIT | oracle |
|---|---|---|---|---|
| greedy, 7% | 2.63 | 2.50 | 1.88 | 1.03 |
| greedy, 14% | 1.54 | 1.47 | 1.27 | 1.00 |
| cost-benefit, 7% | 1.64 | 1.55 | 1.21 | 1.02 |

![WAF per volume](docs/figures/msr_placement.png)

The oracle gets close to 1.0 on every volume, so on real data there's a lot to
gain from knowing how long data will live. SepBIT gets a good part of the way;
counting writes per address helps much less.

### How much spare space is enough?

![WAF vs. spare space](docs/figures/op_msr.png)

Each extra percent of spare space buys less than the one before. With greedy
GC and no separation, going from 5% to 7% saves 0.38 WAF per percent; past 20%
it saves under 0.02. Around 10–14% is where it flattens, both on the real
traces and on synthetic workloads (`python3 scripts/op_knee.py results/msr_op.csv`).

Hot/cold separation is worth spare space: greedy + SepBIT at 14% (1.27) does as
well as no separation at 20% (1.27). That is about 6% of the drive's capacity
handed back to the user.

Then the ML part (greedy, 7%):

- Trained on 5 volumes and tested on 7 others it had never seen, the decision tree did worse than SepBIT on 6 of 7 (it edged ahead only on src1_2: 1.74 vs 1.77).
- Trained on a volume's own data, it beat SepBIT on 2 of 4 (mds_0 1.58 vs 1.60, wdev_0 1.75 vs 1.85).
- Letting SepBIT decide first and using the tree only to split the rest lands within about 4% of SepBIT, either way.

To find out why it loses, I ran `bash scripts/ml_compare.sh` (same 5 training
and 7 test volumes, SepBIT's GC rules for every method):

- More data doesn't help: gradient boosting trained on 1% of the rows already
  predicts lifetime with R² 0.848; all 5.6 million rows only get it to 0.854.
- A bigger model helps a little, not enough: going from a 1.3 KB tree to a
  79 KB gradient-boosted model (100 trees) lowers the average WAF over the 7
  volumes from 2.02 to 1.90, still behind SepBIT's 1.81.
- Three extra features (hour of day, position on the drive, seconds since the
  last write) don't help: R² barely moves and WAF gets slightly worse.

So a bigger model or more features alone doesn't win. The gap to the oracle is
real, and a large part of the missing information lives on the host (which
file, which application).

What did help was changing how the prediction is used (`bash scripts/ml_cost.sh`).
The model used to sort data with fixed boundaries (e.g. "dies within 1/8 of the
capacity = hot"). Instead, compare the predicted lifetime with SepBIT's moving
threshold ell (how long recently collected hot blocks lived), and split the
rest at 4 ell and 16 ell into three more groups:

| Method | mean WAF, 7 volumes | volumes beating SepBIT |
|---|---|---|
| SepBIT | 1.81 | |
| decision tree, fixed boundaries | 2.02 | 1 |
| SepBIT rule split into 4 groups (control, no model) | 1.75 | 7 |
| decision tree + ell, 4 groups | 1.72 | 7 |

The same 1.3 KB tree goes from 2.02 to 1.72. But part of that is just having
more groups: SepBIT's own rule split into the same 4 groups already gets 1.75.
So roughly 3/5 of the gain comes from more groups and 2/5 from the model.
Training the model to be slow to call data hot (quantile loss) only helped with
fixed boundaries (2.02 → 1.89) and made no difference once ell was used.

Two more checks:
- Training only on the first half of each volume's own trace and measuring on
  the second half (`bash scripts/ml_online.sh`): 1.58 on average, vs SepBIT
  1.68 and the 4-group control 1.63; it beats the control on 5 of 7 volumes.
- At 14% OP the model ties the 4-group control (both 1.21, SepBIT 1.23). With
  more spare space the model's edge disappears.

Three more checks (7% OP, same 5 training and 7 test volumes):

- **Does it survive another seed?** (`bash scripts/ml_seeds.sh`) Re-sampling the
  training rows and retraining with 5 seeds gives 1.714 on average (std 0.007).
  The gain over the control is 0.037 ± 0.007, and the worst seed still gains
  0.033. The model beats the control on 6 of 7 volumes (paired t-test p = 0.04).
  So the gain is real but small, and web_0 carries the most of it (without it
  the other six gain 0.025 on average).
- **Do more groups help?** (`bash scripts/ml_splits.sh`) Going from 2 to 3 to 4
  groups helps; beyond that it stops. The rule gets 1.75 with 4, 6 or 8 groups,
  and splitting at 2/8, 4/16 or 8/64 times ell makes little difference. At 14%
  OP, 8 groups are worse than 4 because the extra open blocks eat spare space.
- **Train the model on the question it answers.** (`bash scripts/ml_ell_target.sh`)
  The model learned lifetime on a fixed scale but is compared with ell at run
  time. Giving it the current ell as a feature and training it on
  lifetime ÷ ell gives 1.694 over 3 seeds, the best so far, but it beats the
  original model on only 4 of 7 volumes (p = 0.38), so that is not settled.
  Classifying the group directly does not help (1.749, same as the control),
  even though its accuracy is higher than SepBIT's rule (0.72 vs 0.68).

Two more ideas that turned out not to be needed:

- **Let the model group GC'd data too** (`bash scripts/ml_gc_model.sh`). Keep the
  model's predicted lifetime from the host write and, at GC time, group by
  predicted minus age (falling back to SepBIT's "age" once the prediction has
  run out). Over 5 seeds: 1.710 vs 1.714 with SepBIT's GC rule, a difference of
  0.004 ± 0.008 (better on 4 of 7, p = 0.55). For data that survived until GC,
  its age is already a good enough hint.
- **Retrain on recent data?** (`bash scripts/ml_retrain.sh`) Split each
  volume's week into quarters and always test on the last one. Training on Q1
  only (stale) gives 1.299, Q3 only (recent) 1.309, Q1-Q3 (all) 1.296: about the
  same, and all beat the 4-group control (1.349) on 6 of 7 volumes. Within this
  week the servers behave steadily enough that training once is enough.

One fairness fix along the way: the learned modes reported one stream more than
they used, so GC kept one extra free block for them. With that fixed the tree
gets 1.714 instead of 1.72, and with only 2 groups it gets 1.79 vs SepBIT's
1.81 (better on 3 of 7 volumes), so a small difference.

![Where the learned placement's gain comes from](docs/figures/ml.png)

### DRAM-less controllers: when the mapping table doesn't fit

Many consumer SSD controllers have no DRAM, so only part of the L2P table
(4 bytes per page, about 1 GB for a 1 TB drive) fits in on-chip SRAM or in a
host memory buffer (HMB). The rest lives in flash as map pages. A lookup that
misses has to read a map page, and a changed map page that gets pushed out has
to be written back, which is write amplification of its own. `--map-cache=F`
caches a fraction F of the map pages (LRU); `bash scripts/map_cache.sh` sweeps
it over the 12 MSR volumes (greedy, 7% OP). "Extra" is map pages written back
per host write.

| cached part of the map | no separation | SepBIT |
|---|---|---|
| 1/1024 (a few MB of SRAM per TB) | 2.63 → 3.23 (+0.60) | 1.88 → 2.33 (+0.45) |
| 1/256 | +0.46 | +0.33 |
| 1/64 | +0.31 | +0.20 |
| 1/16 (a 64 MB HMB per TB) | 2.63 → 2.83 (+0.20) | 1.88 → 1.98 (+0.10) |
| 1/4 | +0.08 | +0.03 |

- With an SRAM-sized cache the map traffic adds about a quarter to SepBIT's WAF.
  An HMB-sized cache brings that down to about 5%.
- Hot/cold separation also halves the map traffic: every page GC moves changes
  its map entry too, and those entries are scattered. Fewer GC copies means
  fewer map updates.
- The hit rate alone is misleading. At 1/1024 SepBIT's hit rate is slightly
  lower than no separation (0.77 vs 0.78), yet it reads fewer map pages per host
  write (0.45 vs 0.60), because it does fewer GC copies and so fewer lookups.

Simplifications: map pages are counted as extra flash writes but don't take
space or get garbage collected themselves; there is no batching of map updates
(real firmware coalesces them), so these numbers are on the high side; and the
traces are write-only, so almost every cached map page is dirty.

### Power loss: rebuilding the mapping table

The L2P table lives in RAM, so after a sudden power loss the drive has to
rebuild it. Each flash page carries a small spare area (OOB) where the FTL
writes the page's LPN and a version number; the newest version of each LPN
wins. Reading the OOB of every page works but is slow, so firmware saves the
table to flash now and then (a checkpoint) and after a crash only scans blocks
written since the last one. `--checkpoint=F` saves the table every F × capacity
host writes. Just before each save the simulator pretends the power went out,
rebuilds the table from the last checkpoint plus the OOB scan, and compares it
entry by entry with the real table. `bash scripts/rebuild.sh` runs this on the
12 MSR volumes (greedy, 7% OP). "Scan" is the share of all physical pages read
during a rebuild.

| checkpoint every | map writes per host write | scan, no separation | scan, SepBIT |
|---|---|---|---|
| 1/16 capacity | 0.016 | 5.8% | 4.2% |
| 1/4 capacity | 0.004 | 11.5% | 9.0% |
| 1 capacity | 0.001 | 19.1% | 16.3% |
| 4 capacities | 0.0003 | 27.2% | 25.0% |
| never | 0 | 99.9% | 99.6% |

- All rebuilt tables matched the real ones exactly (96 runs, about 6,000
  simulated crashes, 0 wrong entries).
- The trade-off is plain: checkpointing 4× more often costs 4× more map writes,
  and the scan shrinks by less than that. The checkpoint cost is about
  1 / (1024 × F) per host write, since one 4 KiB map page holds 1024 entries.
- Even with a rare checkpoint the scan stays far below a full scan, because
  blocks full of cold data are never rewritten and can be skipped. That is
  another reason to keep cold data apart.
- SepBIT scans about a quarter less at frequent checkpoints, because it does
  fewer GC writes between checkpoints.
- TRIM isn't logged in this model, so a trimmed LPN whose old data is still on
  flash comes back after a rebuild. The unit test shows it; the MSR traces have
  no TRIMs, so it doesn't show up here. Real firmware logs TRIMs for this.

Simplifications: the crash is always placed just before a checkpoint (the worst
moment); checkpoint writes are counted but not added to WAF; scan cost is
counted in pages read, with no timing.

### Write latency: when GC runs in the write path

WAF tells you how much the drive writes, not how long a host write waits.
`--latency=F` adds a simple queue: writes arrive at a fixed rate (F times the
peak rate with no GC, 8 dies at 600 µs per program), and each write has to wait
for whatever GC did inside it (50 µs read + 600 µs program per copied page,
3 ms per erase, spread over the 8 dies). There is no write buffer and no
background GC, so this is the worst case firmware tries to hide.

Two ways to run GC:
- **burst** (what the simulator did so far): when free blocks run out, the
  write that hit the limit collects whole victims until there are enough again.
- **paced** (`--gc-soft=N`): once free blocks drop below the limit + N, every
  host write copies a few pages of the current victim, about twice the rate
  needed to keep up (valid / (pages per block − valid)).

`bash scripts/latency.sh` runs both on the 12 MSR volumes (greedy, 7% OP,
load 0.2). Latency is in ms, the median over volumes.

| placement | GC | WAF | mean | p99 | p99.9 | max |
|---|---|---|---|---|---|---|
| no separation | burst | 2.63 | 9.1 | 53.5 | 59.8 | 72.0 |
| host / GC split (`sepgc`) | burst | 2.55 | 7.2 | 41.5 | 57.5 | 63.4 |
| host / GC split (`sepgc`) | paced | 2.60 | 2.7 | 20.2 | 28.6 | 40.3 |
| SepBIT | burst | 1.88 | 4.2 | 52.9 | 88.4 | 140.3 |
| SepBIT | paced | 1.91 | 1.5 | 22.7 | 42.2 | 82.1 |

- Lower WAF doesn't mean a better tail. With burst GC, SepBIT halves the mean
  latency but its p99.9 and worst case get worse (88 vs 60 ms, 140 vs 72 ms).
  The write that runs out of free blocks sometimes has to collect many victims
  in a row: on the median volume the worst single write waited for 1,518 page
  copies, against 865 without separation. With six open blocks, the GC copies
  themselves keep using up free blocks.
- Paced GC fixes most of that for 1–2% more WAF: SepBIT's p99 drops from 53
  to 23 ms and the worst case from 140 to 82 ms.
- Paced GC needs GC copies to go to their own block. With no separation at
  all (one open block for everything), pacing interleaves cold GC copies with
  hot host writes in the same block, WAF goes from 2.63 to 4.31, and 4 of 12
  volumes can't keep up with the load any more. Just giving GC its own block
  (`sepgc`) brings it back to 2.60.

Simplifications: one FIFO queue with the dies lumped together, fixed arrival
rate instead of the trace's timing, no read traffic, no write cache, no
suspend/resume of program and erase.

### Does LLM serving wear out an SSD?

When a chatbot answers, it keeps intermediate results for every token it has
read, called the KV cache. Saving them lets the next turn skip that work, but
they are huge, so servers spill them to SSDs. The
[Gandalf paper](https://arxiv.org/abs/2610.30791) (October 2026) estimates that
this can use up a drive in days to months. Its simulator takes WAF as 1 and
says the lifetimes may therefore be too long. (The authors did check it against
an SSD emulator at small scale, but don't report a WAF.) I measured the WAF with
a simulated FTL, and the lifetimes come out too short instead.

The reason is what "rated endurance" means. A drive rated for 1 drive write per
day (DWPD) is rated for small random writes, which already include a lot of
write amplification. The Micron 7450 spec lists both cases for the same drive:

| Drive | 4K random writes (the rating) | 128K sequential writes | ratio |
|---|---|---|---|
| PRO 960 GB, 1 DWPD | 1,700 TB | 6,400 TB | 3.76 |
| MAX 800 GB, 3 DWPD | 4,300 TB | 7,800 TB | 1.81 |

So the question is where KV cache writes fall between those two columns.
`tools/kv_trace.py` replays a request trace through a 100 GB DRAM + 1 TB SSD
cache with LRU eviction, and ftlsim measures the WAF of what reaches the SSD.
I set the simulated spare space so that 4K random writes give the same ratio as
the spec (17% for 1 DWPD, 46% for 3 DWPD). Two public traces: Qwen chat (2
hours) and Claude Code sessions. "Hybrid" models mix normal attention with
linear attention, which adds one large state (150 or 450 MB) per request.

1 DWPD drive, greedy GC:

| Trace | Model | drive writes per day | WAF | days, WAF taken as 1 | days, simulated |
|---|---|---|---|---|---|
| Qwen chat | dense | 41 | 1.37 | 43 | 118 |
| Qwen chat | Qwen3.5-27B (hybrid) | 125 | 1.46 | 14 | 37 |
| Qwen chat | Kimi-K3 (hybrid) | 253 | 1.35 | 7 | 20 |
| Claude Code | dense | 37 | 1.31 | 47 | 137 |
| Claude Code | Qwen3.5-27B (hybrid) | 56 | 1.28 | 32 | 94 |
| Claude Code | Kimi-K3 (hybrid) | 60 | 1.05 | 29 | 105 |

- **Counting from the rating is too pessimistic**, by 2.4–3.7× on the 1 DWPD
  drive and 1.7–1.8× on the 3 DWPD drive. That held in all 144 LRU runs, across
  models, drive sizes (1–4 TB), superblock sizes (1–6 GB), GC policies and TRIM
  settings. With only 7% spare space, WAF reaches 1.4–2.4 and the gap is still
  1.6–2.7×.
- **The paper's main point stands.** The amount written is so large that no
  setup came close to five years. The longest was 3.4 years (4 TB, 3 DWPD), and
  most 1 TB cases last weeks to months.
- **Fewer writes don't mean lower WAF.** Keeping linear states in DRAM and only
  KV on the SSD (the basic idea in the paper, not its full policy) cuts Kimi-K3
  writes on Claude Code by 4.6×, but WAF rises from 1.05 to 1.54, so the drive
  lasts 3.1× longer, not 4.6×. The large states were being overwritten in
  big pieces, which is easy on GC. Misses go from 4% to 8%, and on Qwen chat
  from 58% to 95%, because 100 GB can't hold enough states.
- **Leaving 10% of the drive empty works, but only with TRIM.** WAF drops to
  1.01–1.13 and the drive lasts 3–29% longer, for at most 1.3 points more misses.
  Without TRIM the drive doesn't know the space is free, and WAF barely moves.
- **Writing in a ring is not a free win.** It gives a WAF of exactly 1, but it
  throws out data that is still in use. On Qwen chat the drive lasts 34–43%
  longer for 2–7 points more misses. On Claude Code it has to write 11–30% more,
  which cancels the gain, and misses about double.

**Other drives.** The answer depends on one number: sequential endurance divided
by random endurance in the drive's spec. I swept that ratio, setting the spare
space each time so that 4K random writes give a WAF equal to it (6 cases per
row: 2 traces × 3 models).

| Sequential / random in the spec | WAF of KV cache writes | rating underestimates lifetime by |
|---|---|---|
| 1.5 | 1.00–1.02 | 1.5× |
| 2 | 1.01–1.06 | 1.9–2.0× |
| 3 | 1.03–1.25 | 2.4–2.9× |
| 4 | 1.07–1.49 | 2.7–3.7× |
| 5 | 1.15–1.61 | 3.1–4.4× |
| 7 | 1.32–1.82 | 3.9–5.3× |

![Underestimate vs. the ratio in the spec](docs/figures/kv_ratio.png)

The bigger the gap in the spec, the more the rating underestimates. To use this,
find a drive that lists both numbers; most specs only give the random one.
Besides Micron, a [Western Digital brief](https://documents.sandisk.com/content/dam/asset-library/en_us/assets/public/western-digital/collateral/tech-brief/tech-brief-matching-ssd-endurance-to-common-enterprise-applications.pdf)
gives the Ultrastar DC SA210 (SATA) as 0.7 DWPD for sequential use and 0.1 for a
more random workload, a ratio of about 7. With so few digits that is only a rough
hint, but it points the same way.

**Related work.** [LifeKV](https://doi.org/10.1109/IISWC71020.2026.00028)
(IISWC 2026) also looks at the WAF of KV cache writes, but to lower it: it sorts
the data into four groups by how it is used and keeps them apart with FDP. I could
only read the abstract, which doesn't mention drive lifetime. It reports a 44.9%
lower WAF on average (geometric mean of 36 setups). Since WAF can't go below 1,
theirs must have averaged at least 1.8 before the change, higher than the 1.05–1.46
in my main table. I can't tell why from the abstract. At a WAF of 1.8, the rating
of the 1 DWPD drive would underestimate lifetime by about 2.1× instead of 2.4–3.7×.

How far to trust this:

- The converter gives 125 and 253 drive writes per day on the Qwen trace; the
  paper needs 130 and 274. On Claude Code, LRU misses 4.2% here and 4.7% in the
  paper. Other numbers differ more: the paper's LRU writes twice as much on Qwen
  chat, because my cache doesn't rewrite data that is still on the SSD.
- Don't take the Claude Code days literally. With WAF as 1, the paper gets about
  4 months for LRU with Kimi-K3 and I get 29 days. I start all sessions within
  one day, and a slower pace would stretch both of my columns alike. The
  ratio between the columns is the more reliable result.
- The days come from one vendor's spec, and that spec calls its values a
  theoretical maximum. The model also takes sequential writes as WAF 1. If a
  vendor sets its random rating on the safe side, the ratio is too high, and so
  is the underestimate.
- Lifetime uses average wear. In longer runs the most-worn block had 1.2–1.4×
  the average erases; static wear leveling costs 1–2% more WAF and barely narrows that,
  because little of this data is truly cold.
- Repeating the trace four times raised WAF by 3–8%. Other random start times
  for the Claude Code sessions (the trace doesn't have them) moved it by up to 9%.
- There is no file system, and only the cache uses the drive. A real server
  mixing in other small writes would have a higher WAF.

```bash
python3 scripts/kv_endurance.py qwen qwen_traceA_blksz_16.jsonl   # from alibaba-edu/qwen-bailian-usagetraces-anon
python3 scripts/kv_endurance.py cc traces.jsonl                   # from semianalysisai/cc-traces-weka-062126 (1.8 GB)
uv run scripts/plots.py                                           # kv_ratio.png
```

### FDP: what if the host's hints are wrong?

With NVMe FDP, the host tells the drive which data will die together. Good hints
help a lot, bad ones hurt. `--placement=fdp-trust` lets the drive check: it
remembers the last hint for each page (1 byte), and when the page is
overwritten, or GC finds it alive for too long, it knows whether the hint was
right. Hint groups that are right less than 90% of the time (`--trust-min`) are
ignored, and SepBIT decides instead.

WAF on Zipf writes, 14% OP, mean of 3 seeds (`bash scripts/fdp_trust.sh`). "FDP"
always follows the hints and lets GC regroup the data. SepBIT uses no hints:
2.77 with cost-benefit GC, 3.55 with greedy.

| Hints | cost-benefit: FDP | cost-benefit: trust 0.9 | greedy: FDP | greedy: trust 0.9 | greedy: trust 0.99 |
|---|---|---|---|---|---|
| all correct | 1.51 | 1.57 | 2.31 | 2.46 | 2.46 |
| 10% replaced at random | 2.50 | 2.62 | 4.18 | 4.01 | 3.86 |
| 30% replaced at random | 3.30 | 2.73 | 4.12 | 4.00 | 3.67 |
| 50% replaced at random | 3.53 | 2.82 | 4.13 | 3.90 | 3.67 |
| correct, but only "short" or "long" | 2.40 | 2.43 | 3.82 | 3.97 | 3.97 |

- **With cost-benefit GC the check is worth having.** Good hints keep almost all
  of their gain (43% below SepBIT), and with half the hints replaced it ends up
  2% above SepBIT instead of 27%.
- **With greedy GC it is not.** Unless all hints are correct, plain SepBIT is
  better. Following some groups and not others is the worst mix; a stricter
  limit (0.99) helps but still leaves it 3–9% above SepBIT.
- **Correct is not the same as useful.** The short/long hints are never wrong, so
  the check always trusts them, yet with greedy GC they do worse than SepBIT.
  The check measures accuracy, not whether following the hint lowers WAF.
- It never quite gets back to SepBIT. About half of that gap is the cost of more
  open blocks (11 groups instead of 6), which use up spare space.
- With 7% OP the picture is the same, but the worst case with cost-benefit GC is
  6% above SepBIT (5.09 vs 4.82).

These runs write 15 drive capacities before measuring. The first fill follows the
hints too, and that takes long to fade: after only 3 capacities, greedy with
perfect hints looks like 1.81 instead of 2.46. This was tested on Zipf writes
only, not on real traces.

### Synthetic workloads

- Zipf writes, 14% OP: SepBIT cuts WAF from 4.62 to 3.55. On uniform random writes no separation helps; extra open blocks just eat spare space.
- `cost-benefit` beats `greedy` when writes are skewed and loses when they're uniform.
- FDP host hints: perfect hints give 1.93. If half the hints are wrong and GC must keep data inside the hinted group, WAF is 5.03, worse than no hints (4.62). If the drive is allowed to regroup data during GC, it drops to 4.14.
- Wear leveling on a drive where 80% of the data is never rewritten:

  ![Erase counts](docs/figures/erase.png)

  Dynamic wear leveling does nothing here: it only picks among free blocks, and the blocks holding cold data never become free. Static wear leveling moves the cold data out, so the spread (std) drops from 44.7 to 5.1 for 7% more WAF. It only moves blocks that stayed untouched while the average block was erased three times; going by erase count alone also moved live data, and with KV cache writes one block wore 4.7× faster than average. Where the cold data goes matters: putting it back with hot data raised WAF from 1.16 to 3.68 in a test; parking it on the most-worn free block kept it at 1.33.

## Limitations

- Writes smaller than 4 KiB are counted as full-page writes.
- For real traces only writes are kept, and the address space is squeezed to the part that was actually written (in 1 MiB chunks).
- The latency model is a single queue with fixed timings, not a full SSD timing model (see above).

## Layout

```
src/        simulator (nand, ftl, gc_policy, placement, predictor, map_cache, latency, workload, sim, main)
tests/      correctness tests
tools/      trace converters, KV cache model
scripts/    experiment grids, KV cache endurance, ML training and pipelines
```
