// Correctness tests: shadow map, invariants, and theory checks on WAF.
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "ftl.h"
#include "predictor.h"
#include "sim.h"
#include "workload.h"

using namespace ftl;

namespace {

int g_failed = 0;

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::printf("    CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failed;                                                       \
    }                                                                   \
  } while (0)

FtlConfig small_config(const std::string& gc, const std::string& placement, double op) {
  FtlConfig cfg;
  cfg.geo.num_blocks = 256;
  cfg.geo.pages_per_block = 64;
  cfg.op_ratio = op;
  cfg.gc_policy = gc;
  cfg.placement = placement;
  cfg.verify = true;
  return cfg;
}

void test_sequential_waf_is_one() {
  for (const char* gc : {"greedy", "cost-benefit", "fifo"}) {
    Ftl ftl(small_config(gc, "none", 0.07));
    fill_sequential(ftl);
    ftl.reset_stats();
    SequentialWorkload wl(ftl.logical_pages(), 8);
    run(ftl, wl, 5 * ftl.logical_pages(), {true, 1000, 1});
    ftl.check_invariants();
    std::printf("    %-13s seq WAF = %.5f\n", gc, ftl.stats().waf());
    CHECK(ftl.stats().waf() == 1.0);
    CHECK(ftl.stats().gc_copies == 0);
  }
}

void test_random_with_shadow_all_configs() {
  for (const char* gc : {"greedy", "cost-benefit", "fifo"}) {
    for (const char* pl : {"none", "sepgc", "wcount", "sepbit", "sepbit4", "sepbit-split"}) {
      for (bool wear : {false, true}) {
        FtlConfig cfg = small_config(gc, pl, 0.14);
        cfg.wear_aware_alloc = wear;
        Ftl ftl(cfg);
        fill_sequential(ftl);
        ZipfWorkload wl(ftl.logical_pages(), 0.9, 7);
        run(ftl, wl, 6 * ftl.logical_pages(), {true, 500, 3});
        // Read every page back against the shadow map.
        for (Lpn l = 0; l < ftl.logical_pages(); ++l) ftl.read(l);
        ftl.check_invariants();
        CHECK(ftl.stats().waf() >= 1.0);
      }
    }
  }
}

void test_trim() {
  Ftl ftl(small_config("greedy", "none", 0.07));
  fill_sequential(ftl);
  for (Lpn l = 0; l < ftl.logical_pages(); l += 2) ftl.trim(l);
  for (Lpn l = 0; l < ftl.logical_pages(); ++l) ftl.read(l);
  CHECK(ftl.stats().unmapped_reads == (ftl.logical_pages() + 1) / 2);
  ftl.check_invariants();

  // With half the device trimmed, uniform writes to the other half see an
  // effective OP far above 7%, so WAF must drop well below the full-device case.
  ftl.reset_stats();
  std::mt19937_64 rng(5);
  std::uniform_int_distribution<uint64_t> d(0, ftl.logical_pages() / 2 - 1);
  for (uint64_t i = 0; i < 4 * ftl.logical_pages(); ++i) ftl.write(static_cast<Lpn>(2 * d(rng) + 1));
  double trimmed_waf = ftl.stats().waf();

  Ftl full(small_config("greedy", "none", 0.07));
  fill_sequential(full);
  UniformWorkload wl(full.logical_pages(), 5);
  run(full, wl, 4 * full.logical_pages());
  full.reset_stats();
  run(full, wl, 4 * full.logical_pages());
  std::printf("    WAF trimmed-half = %.3f, full device = %.3f\n", trimmed_waf, full.stats().waf());
  CHECK(trimmed_waf < full.stats().waf() * 0.6);
  ftl.check_invariants();
}

// FIFO under uniform random writes has a closed form; the simulator must match.
void test_fifo_matches_model() {
  for (double op : {0.07, 0.14, 0.28}) {
    FtlConfig cfg;
    cfg.geo.num_blocks = 1024;
    cfg.geo.pages_per_block = 256;
    cfg.op_ratio = op;
    cfg.gc_policy = "fifo";
    Ftl ftl(cfg);
    fill_sequential(ftl);
    UniformWorkload wl(ftl.logical_pages(), 11);
    run(ftl, wl, 3 * ftl.logical_pages());
    ftl.reset_stats();
    run(ftl, wl, 5 * ftl.logical_pages());
    double model = fifo_uniform_waf(ftl.effective_alpha());
    double sim = ftl.stats().waf();
    double err = std::fabs(sim - model) / model;
    std::printf("    OP %.2f  sim %.3f  model %.3f  err %.1f%%\n", op, sim, model, 100 * err);
    CHECK(err < 0.02);
  }
}

// Greedy is never worse than FIFO on uniform random writes.
void test_greedy_beats_fifo() {
  double waf[2];
  const char* gcs[2] = {"greedy", "fifo"};
  for (int i = 0; i < 2; ++i) {
    FtlConfig cfg = small_config(gcs[i], "none", 0.07);
    cfg.verify = false;
    Ftl ftl(cfg);
    fill_sequential(ftl);
    UniformWorkload wl(ftl.logical_pages(), 3);
    run(ftl, wl, 3 * ftl.logical_pages());
    ftl.reset_stats();
    run(ftl, wl, 5 * ftl.logical_pages());
    waf[i] = ftl.stats().waf();
  }
  std::printf("    greedy %.3f  fifo %.3f\n", waf[0], waf[1]);
  CHECK(waf[0] <= waf[1]);
}

void test_too_small_op_rejected() {
  bool threw = false;
  try {
    FtlConfig cfg = small_config("greedy", "sepbit", 0.001);
    Ftl ftl(cfg);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

void test_analytic_model_values() {
  // alpha = 1 + OP. Larger OP must give lower WAF, and WAF > 1.
  double prev = 1e9;
  for (double op : {0.07, 0.14, 0.28, 1.0}) {
    double w = fifo_uniform_waf(1.0 + op);
    CHECK(w > 1.0 && w < prev);
    prev = w;
  }
}

// Cold data that is never rewritten pins blocks at a low erase count.
// Static WL must bound the spread; it costs extra copies (counted in WAF).
void test_static_wear_leveling() {
  struct Result { uint32_t spread; double waf; uint64_t wl; };
  auto run_case = [](uint32_t delta) {
    FtlConfig cfg = small_config("greedy", "none", 0.14);
    cfg.static_wl_delta = delta;
    cfg.static_wl_period = 4;
    Ftl ftl(cfg);
    fill_sequential(ftl);
    // 10% of the space takes every write; the other 90% stays cold forever.
    HotColdWorkload wl(ftl.logical_pages(), 0.1, 1.0, 9);
    run(ftl, wl, 20 * ftl.logical_pages(), {true, 2000, 4});
    for (Lpn l = 0; l < ftl.logical_pages(); ++l) ftl.read(l);
    ftl.check_invariants();
    EraseSummary e = erase_summary(ftl.nand());
    return Result{e.max - e.min, ftl.stats().waf(), ftl.stats().wl_copies};
  };
  Result off = run_case(0), on = run_case(10);
  std::printf("    spread off %u / on %u, WAF off %.3f / on %.3f, wl copies %llu\n",
              off.spread, on.spread, off.waf, on.waf, (unsigned long long)on.wl);
  CHECK(off.wl == 0);
  CHECK(on.wl > 0);
  CHECK(on.spread < off.spread / 2);
  CHECK(on.spread <= 2 * 10);  // delta plus slack for the check period
  CHECK(on.waf > off.waf);
}

// No cold data, only uneven wear left from an earlier phase. Static WL used to
// park live data on the most-worn block, which GC emptied right away, so the
// same block was picked again and again (max erases 3x the mean).
void test_static_wl_without_cold_data() {
  auto run_case = [](uint32_t delta) {
    FtlConfig cfg = small_config("greedy", "none", 0.07);
    cfg.static_wl_delta = delta;
    cfg.static_wl_period = 4;
    Ftl ftl(cfg);
    fill_sequential(ftl);
    const uint64_t n = ftl.logical_pages();
    HotColdWorkload uneven(n, 0.1, 1.0, 9);
    run(ftl, uneven, 3 * n, {true, 2000, 4});
    SequentialWorkload wl(n, 8);
    run(ftl, wl, 60 * n, {true, 2000, 4});
    ftl.check_invariants();
    return erase_summary(ftl.nand());
  };
  EraseSummary off = run_case(0), on = run_case(8);
  std::printf("    max / mean erases: off %u / %.1f, on %u / %.1f\n", off.max, off.mean,
              on.max, on.mean);
  CHECK(on.max <= 1.1 * off.max);
  CHECK(on.max < 2 * on.mean);
  CHECK(on.stddev < off.stddev);
}

void test_death_times() {
  // t=1 W0, t=2 W1, T0, t=3 W1, t=4 W0
  Recording rec;
  rec.add({Op::kWrite, 0, 1}, 4);
  rec.add({Op::kWrite, 1, 1}, 4);
  rec.add({Op::kTrim, 0, 1}, 4);
  rec.add({Op::kWrite, 1, 1}, 4);
  rec.add({Op::kWrite, 0, 1}, 4);
  DeathTimes d = death_times(rec, 4);
  CHECK(d[1] == 3);       // trimmed after t=2, dies before the write at t=3
  CHECK(d[2] == 3);       // overwritten at t=3
  CHECK(d[3] == kNever);
  CHECK(d[4] == kNever);
}

// Runs one placement over an identical recorded Zipf stream.
double zipf_waf(const std::string& placement, double noise = 0.0,
                const std::string& mode = "random", bool persistent = true,
                bool verify = false) {
  FtlConfig cfg;
  cfg.geo.num_blocks = 1024;
  cfg.geo.pages_per_block = 128;
  cfg.op_ratio = 0.14;
  cfg.placement = placement;
  cfg.verify = verify;
  const uint64_t n = Ftl::logical_pages_for(cfg);
  ZipfWorkload wl(n, 0.99, 21);
  Recording rec = record_synthetic(wl, n, true, 2 * n, 4 * n);
  PlacementOptions popt;
  popt.logical_pages = n;
  popt.hint_noise = noise;
  popt.hint_mode = mode;
  popt.fdp_persistent = persistent;
  if (placement_needs_future(placement)) {
    popt.death = std::make_shared<const DeathTimes>(death_times(rec, n));
  }
  Ftl ftl(cfg, make_victim_policy("greedy"), make_placement(placement, popt));
  replay(ftl, rec, {verify, verify ? 50000u : 0u, 2});
  if (verify) ftl.check_invariants();
  return ftl.stats().waf();
}

void test_oracle_and_hints() {
  double none = zipf_waf("none"), sepbit = zipf_waf("sepbit");
  double oracle = zipf_waf("oracle", 0.0, "random", true, true);
  double fdp = zipf_waf("fdp", 0.0, "random", true, true);
  double fdp_noisy = zipf_waf("fdp", 0.5);
  double fdp_noisy_initial = zipf_waf("fdp", 0.5, "random", false, true);
  double fdp_coarse = zipf_waf("fdp", 0.0, "coarse");
  std::printf("    none %.3f  sepbit %.3f  oracle %.3f\n", none, sepbit, oracle);
  std::printf("    fdp %.3f  coarse %.3f  50%% noise: persistent %.3f / initial %.3f\n",
              fdp, fdp_coarse, fdp_noisy, fdp_noisy_initial);
  CHECK(oracle < sepbit);
  CHECK(sepbit < none);
  CHECK(oracle <= fdp);
  CHECK(fdp < fdp_coarse);
  CHECK(fdp < fdp_noisy);
  CHECK(fdp_noisy_initial < fdp_noisy);  // device-side regrouping repairs bad hints
}

// fdp-trust follows good hints, drops bad ones, and stays consistent.
void test_fdp_trust() {
  struct Out { double waf, followed; };
  auto run_case = [](const std::string& placement, double noise, double trust_min,
                     bool verify) {
    FtlConfig cfg;
    cfg.geo.num_blocks = 1024;
    cfg.geo.pages_per_block = 128;
    cfg.op_ratio = 0.14;
    cfg.placement = placement;
    cfg.verify = verify;
    const uint64_t n = Ftl::logical_pages_for(cfg);
    ZipfWorkload wl(n, 0.99, 21);
    Recording rec = record_synthetic(wl, n, true, 2 * n, 4 * n);
    PlacementOptions popt;
    popt.logical_pages = n;
    popt.hint_noise = noise;
    popt.fdp_persistent = false;
    popt.trust_min = trust_min;
    if (placement_needs_future(placement)) {
      popt.death = std::make_shared<const DeathTimes>(death_times(rec, n));
    }
    Ftl ftl(cfg, make_victim_policy("greedy"), make_placement(placement, popt));
    replay(ftl, rec, {verify, verify ? 50000u : 0u, 2});
    if (verify) ftl.check_invariants();
    double followed = -1;
    if (auto* ft = dynamic_cast<const FdpTrustPlacement*>(&ftl.placement())) {
      followed = static_cast<double>(ft->followed()) / (ft->followed() + ft->fell_back());
    }
    return Out{ftl.stats().waf(), followed};
  };
  Out perfect = run_case("fdp-trust", 0.0, 0.9, true);
  Out noisy = run_case("fdp-trust", 0.5, 0.9, true);
  Out never = run_case("fdp-trust", 0.5, 1.01, false);
  double sepbit = run_case("sepbit", 0, 0, false).waf;
  double fdp_noisy = run_case("fdp", 0.5, 0, false).waf;
  std::printf("    perfect %.3f (followed %.3f)  50%% noise %.3f (followed %.3f)\n",
              perfect.waf, perfect.followed, noisy.waf, noisy.followed);
  std::printf("    never trust %.3f (followed %.3f)  sepbit %.3f  fdp-initial 50%% %.3f\n",
              never.waf, never.followed, sepbit, fdp_noisy);
  CHECK(perfect.followed > 0.999);  // perfect hints are never doubted
  CHECK(perfect.waf < sepbit);
  CHECK(noisy.followed < perfect.followed);
  CHECK(noisy.waf < fdp_noisy);     // dropping bad hints beats following them
  // Followed only before any evidence: the sequential fill (1 of 7 capacities).
  CHECK(never.followed < 0.2);
}

// Hand-written stump: write_count (feature 2) <= 3 -> class 4, else class 0.
void test_ml_placement() {
  const std::string path = "build/test_stump.tree";
  {
    std::FILE* f = std::fopen(path.c_str(), "w");
    std::fprintf(f, "ftl-tree v1 3 %d\n", FeatureExtractor::kNumFeatures);
    std::fprintf(f, "2 3.5 1 2 0\n-1 0 -1 -1 4\n-1 0 -1 -1 0\n");
    std::fclose(f);
  }
  DecisionTree tree;
  tree.load(path);
  FeatureExtractor::Features x{};
  x[2] = 1;
  CHECK(tree.predict(x) == 4);
  x[2] = 9;
  CHECK(tree.predict(x) == 0);
  CHECK(tree.depth() == 1);

  // Two-tree ensemble on the wall-clock gap (feature 8): leaves add up to a
  // log lifetime, which is bucketed into a class at 7.01 / 9.00 / 11.0 / 13.0.
  const std::string gbm_path = "build/test_gbm.tree";
  {
    std::FILE* f = std::fopen(gbm_path.c_str(), "w");
    std::fprintf(f, "ftl-gbm v1 2 %d 8.0\n", FeatureExtractor::kNumFeatures);
    std::fprintf(f, "3\n8 10 1 2 0\n-1 0 -1 -1 -2.0\n-1 0 -1 -1 2.0\n");
    std::fprintf(f, "1\n-1 0 -1 -1 0.5\n");
    std::fclose(f);
  }
  DecisionTree gbm;
  gbm.load(gbm_path);
  CHECK(gbm.num_trees() == 2 && gbm.num_nodes() == 4);
  CHECK(gbm.uses_feature(8) && !gbm.uses_feature(2));
  x[8] = 3;   // 8 - 2 + 0.5 = 6.5  -> class 0
  CHECK(gbm.predict(x) == 0);
  x[8] = 12;  // 8 + 2 + 0.5 = 10.5 -> class 2
  CHECK(gbm.predict(x) == 2);
  CHECK(std::abs(gbm.predict_value(x) - 10.5f) < 1e-5f);

  bool rejected = false;
  try {
    MlPlacement bad(path, "ell2");  // class-only tree has no lifetime output
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  CHECK(rejected);

  // Host groups by lifetime relative to ell: <ell, then one per split passed.
  const std::vector<double> splits = {4, 16};
  CHECK(SepBitPlacement::ell_group(5, 10, splits) == 0);
  CHECK(SepBitPlacement::ell_group(10, 10, splits) == 1);
  CHECK(SepBitPlacement::ell_group(40, 10, splits) == 2);
  CHECK(SepBitPlacement::ell_group(1000, 10, splits) == 3);
  CHECK(SepBitPlacement::ell_group(1000, 10, {}) == 1);
  // The learned ell modes use exactly as many streams as the rule control, so
  // both reserve the same number of free blocks for GC.
  CHECK(MlPlacement(gbm_path, "ell4").num_streams() ==
        SepBitPlacement(std::vector<double>{4, 16}).num_streams());
  CHECK(MlPlacement(gbm_path, "ell2").num_streams() == SepBitPlacement().num_streams());
  CHECK(MlPlacement(gbm_path, "ell", {2, 8, 32, 128}).num_streams() ==
        SepBitPlacement(std::vector<double>{2, 8, 32, 128}).num_streams());

  // ellcls needs a class tree, ellrel a lifetime (regression) model.
  bool cls_rejects_gbm = false, rel_rejects_tree = false;
  try { MlPlacement p(gbm_path, "ellcls"); } catch (const std::invalid_argument&) { cls_rejects_gbm = true; }
  try { MlPlacement p(path, "ellrel"); } catch (const std::invalid_argument&) { rel_rejects_tree = true; }
  CHECK(cls_rejects_gbm && rel_rejects_tree);

  for (const char* gc : {"age", "sepbit", "hybrid", "ell2", "ell4", "ell", "ellrel", "ellcls"}) {
    FtlConfig cfg = small_config("greedy", "ml", 0.14);
    const std::string mode = gc;
    const bool lifetime_model = mode.rfind("ell", 0) == 0 && mode != "ellcls";
    auto placement = std::make_unique<MlPlacement>(lifetime_model ? gbm_path : path, gc,
                                                   std::vector<double>{2, 8, 32, 128});
    Ftl ftl(cfg, make_victim_policy("greedy"), std::move(placement));
    fill_sequential(ftl);
    ZipfWorkload wl(ftl.logical_pages(), 0.99, 4);
    run(ftl, wl, 6 * ftl.logical_pages(), {true, 500, 6});
    for (Lpn l = 0; l < ftl.logical_pages(); ++l) ftl.read(l);
    ftl.check_invariants();
  }

  // Model-driven GC grouping: same invariants, and only for lifetime models.
  for (const char* gc : {"ell4", "ellrel"}) {
    FtlConfig cfg = small_config("greedy", "ml", 0.14);
    auto placement = std::make_unique<MlPlacement>(gbm_path, gc);
    placement->set_model_gc(true);
    Ftl ftl(cfg, make_victim_policy("greedy"), std::move(placement));
    fill_sequential(ftl);
    ZipfWorkload wl(ftl.logical_pages(), 0.99, 5);
    run(ftl, wl, 6 * ftl.logical_pages(), {true, 500, 6});
    for (Lpn l = 0; l < ftl.logical_pages(); ++l) ftl.read(l);
    ftl.check_invariants();
  }
  bool gc_rejects_cls = false;
  try { MlPlacement(path, "ellcls").set_model_gc(true); } catch (const std::invalid_argument&) { gc_rejects_cls = true; }
  CHECK(gc_rejects_cls);

  // ell trajectory: unknown (-1) until SepBIT collects its first hot block,
  // then a finite value on the feature scale for every later write.
  {
    FtlConfig cfg = small_config("greedy", "sepbit", 0.14);
    const uint64_t n = Ftl::logical_pages_for(cfg);
    ZipfWorkload wl(n, 0.99, 7);
    Recording rec = record_synthetic(wl, n, true, 2 * n, 2 * n);
    std::vector<float> ell = ell_trajectory(cfg, rec, n);
    CHECK(ell.size() >= rec.writes + 1);
    CHECK(ell[1] < 0);              // first write: nothing collected yet
    CHECK(ell[rec.writes] > 0);     // by the end ell is known
    size_t first_known = 1;
    while (first_known <= rec.writes && ell[first_known] < 0) ++first_known;
    bool stays_known = true;
    for (size_t t = first_known; t <= rec.writes; ++t) stays_known &= ell[t] >= 0;
    CHECK(stays_known);
  }
}

// Recorded replay must reproduce the streaming driver exactly.
void test_replay_matches_run() {
  FtlConfig cfg = small_config("greedy", "sepbit", 0.14);
  cfg.verify = false;
  const uint64_t n = Ftl::logical_pages_for(cfg);
  Ftl a(cfg);
  fill_sequential(a);
  ZipfWorkload wa(n, 0.9, 5);
  run(a, wa, 2 * n);
  a.reset_stats();
  run(a, wa, 3 * n);

  ZipfWorkload wb(n, 0.9, 5);
  Recording rec = record_synthetic(wb, n, true, 2 * n, 3 * n);
  Ftl b(cfg);
  replay(b, rec);
  CHECK(a.stats().nand_writes == b.stats().nand_writes);
  CHECK(a.stats().host_writes == b.stats().host_writes);
}

// DRAM-less mapping cache: LRU behaviour, and it must not change data WAF.
void test_map_cache() {
  // 4 entries per map page, room for 2 map pages.
  MapCache c(4, 2);
  c.access(0, true);   // page 0: miss
  c.access(1, false);  // page 0: hit
  c.access(4, false);  // page 1: miss
  c.access(8, false);  // page 2: miss, evicts page 0 (dirty) -> write-back
  c.access(5, false);  // page 1: hit
  c.access(12, true);  // page 3: miss, evicts page 2 (clean)
  CHECK(c.lookups() == 6);
  CHECK(c.misses() == 4);
  CHECK(c.writebacks() == 1);

  // Same writes with and without the cache: identical data-side behaviour.
  FtlConfig base = small_config("greedy", "sepbit", 0.14);
  base.verify = false;
  FtlConfig cached = base;
  cached.map_cache_ratio = 0.05;
  Ftl a(base), b(cached);
  const uint64_t n = a.logical_pages();
  ZipfWorkload wa(n, 0.9, 11), wb(n, 0.9, 11);
  fill_sequential(a);
  fill_sequential(b);
  run(a, wa, 4 * n);
  run(b, wb, 4 * n);
  CHECK(a.stats().nand_writes == b.stats().nand_writes);
  CHECK(a.stats().map_lookups == 0 && b.stats().map_lookups > 0);
  CHECK(b.stats().map_reads > 0 && b.stats().map_writes > 0);
  CHECK(b.stats().waf_with_map() > b.stats().waf());

  // Sequential overwrite with a tiny cache: one miss per map page touched,
  // so about one map read per page_size/4 host writes.
  FtlConfig seq = base;
  seq.placement = "none";
  seq.map_cache_ratio = 1e-9;  // rounds up to a single cached map page
  Ftl s(seq);
  const uint64_t m = s.logical_pages();
  fill_sequential(s);
  s.reset_stats();
  fill_sequential(s);
  const uint64_t per_page = seq.geo.page_size / 4;
  CHECK(s.stats().map_reads <= m / per_page + 2);
}

// Power-loss recovery from OOB (+ checkpoints) must give back the live table.
void test_power_loss_rebuild() {
  FtlConfig cfg = small_config("greedy", "sepbit", 0.14);
  cfg.verify = false;
  {
    Ftl ftl(cfg);
    const uint64_t n = ftl.logical_pages();
    fill_sequential(ftl);
    ZipfWorkload wl(n, 0.9, 13);
    run(ftl, wl, 3 * n);
    const Ftl::Rebuild r = ftl.rebuild_check();  // no checkpoint: full scan
    CHECK(r.mismatches == 0 && r.resurrected == 0);
    CHECK(r.pages == ftl.programmed_pages());
  }
  {
    FtlConfig c = cfg;
    c.checkpoint_interval = Ftl::logical_pages_for(c) / 8;
    Ftl ftl(c);
    const uint64_t n = ftl.logical_pages();
    fill_sequential(ftl);
    ZipfWorkload wl(n, 0.9, 13);
    run(ftl, wl, 3 * n);
    CHECK(ftl.stats().rebuilds > 10);
    CHECK(ftl.stats().rebuild_mismatches == 0);
    CHECK(ftl.rebuild_check().mismatches == 0);
    // A checkpoint means scanning only what was written since.
    CHECK(ftl.stats().rebuild_pages_max < ftl.programmed_pages() / 2);
  }
  {
    // TRIMs are not logged: trimmed data still on flash comes back.
    Ftl ftl(cfg);
    fill_sequential(ftl);
    for (Lpn l = 0; l < 100; ++l) ftl.trim(l);
    const Ftl::Rebuild r = ftl.rebuild_check();
    CHECK(r.mismatches == 0);
    CHECK(r.resurrected == 100);
  }
}

// Queue arithmetic, then: GC work shows up as latency.
void test_latency() {
  LatencyConfig lc;
  lc.dies = 1;
  lc.t_prog_us = 100;
  lc.t_erase_us = 3000;
  lc.load = 0.5;  // one arrival every 200 us
  LatencyModel m(lc);
  m.on_write(0, 0, 0, 0);  // 100
  m.on_write(0, 1, 0, 0);  // 3100, leaves 2900 of backlog
  m.on_write(0, 0, 0, 0);  // 2900 wait + 100
  CHECK(std::fabs(m.max_us() - 3100) < 1e-3);
  CHECK(std::fabs(m.percentile_us(0) - 100) < 1e-3);
  CHECK(std::fabs(m.mean_us() - (100 + 3100 + 3000) / 3.0) < 1e-3);

  // Burst GC vs. paced GC (a few pages per host write) on the same writes.
  double p99[2];
  uint64_t max_copies[2];
  for (int i = 0; i < 2; ++i) {
    FtlConfig cfg = small_config("greedy", "sepbit", 0.14);
    cfg.latency.load = 0.1;
    cfg.gc_soft_extra = i ? 4 : 0;
    cfg.checkpoint_interval = Ftl::logical_pages_for(cfg) / 4;
    Ftl ftl(cfg);
    const uint64_t n = ftl.logical_pages();
    fill_sequential(ftl);
    ZipfWorkload wl(n, 0.9, 13);
    run(ftl, wl, 2 * n);
    ftl.reset_stats();
    run(ftl, wl, 2 * n);
    CHECK(ftl.latency()->count() == ftl.stats().host_writes);
    // Busy time matches the work the FTL reported.
    const Stats& s = ftl.stats();
    const double work = (s.host_writes * 600.0 + s.gc_copies * 650.0 + s.erases * 3000.0) / 8;
    const double elapsed = s.host_writes * 600.0 / 8 / cfg.latency.load;
    CHECK(std::fabs(ftl.latency()->busy_frac() - work / elapsed) < 1e-6);
    ftl.check_invariants();
    // Paced GC leaves copies with equal tags on flash until the erase.
    CHECK(ftl.stats().rebuild_mismatches == 0);
    CHECK(ftl.rebuild_check().mismatches == 0);
    p99[i] = ftl.latency()->percentile_us(99);
    max_copies[i] = ftl.latency()->max_copies();
  }
  CHECK(max_copies[1] < max_copies[0]);
  CHECK(max_copies[1] < 64);  // never a whole victim in one write
  CHECK(p99[1] < p99[0]);
}

// JESD219: address skew, sizes, and bounds.
void test_jesd219() {
  const uint64_t n = 10000;
  Jesd219Workload wl(n, 3);
  IoRequest req;
  uint64_t zone[3] = {}, one_page = 0, pages = 0, out = 0;
  const int kReqs = 200000;
  for (int i = 0; i < kReqs; ++i) {
    wl.next(req);
    ++zone[req.lpn < n / 20 ? 0 : req.lpn < n / 5 ? 1 : 2];
    one_page += req.pages == 1;
    pages += req.pages;
    out += req.lpn + req.pages > n;
  }
  std::printf("    zones %.3f / %.3f / %.3f, 1-page %.3f, mean pages %.3f\n",
              zone[0] / double(kReqs), zone[1] / double(kReqs), zone[2] / double(kReqs),
              one_page / double(kReqs), pages / double(kReqs));
  CHECK(std::fabs(zone[0] / double(kReqs) - 0.5) < 0.01);
  CHECK(std::fabs(zone[1] / double(kReqs) - 0.3) < 0.01);
  CHECK(std::fabs(one_page / double(kReqs) - 0.77) < 0.01);
  CHECK(std::fabs(pages / double(kReqs) - 1.97) < 0.03);
  CHECK(out == 0);
}

// --trace-warmup: only writes after the warmup are measured.
void test_trace_warmup() {
  const std::string path = "build/test_warmup.csv";
  std::FILE* f = std::fopen(path.c_str(), "w");
  for (int i = 0; i < 10; ++i) std::fprintf(f, "%d,W,%d,40960\n", i, i * 40960);
  std::fclose(f);
  auto measured = [](const Recording& r) { return r.ops.size() - r.measure_from; };
  CHECK(measured(record_trace(path, 100, 4096, true, 1, 0)) == 100);
  CHECK(measured(record_trace(path, 100, 4096, true, 1, 0, 30)) == 70);
  CHECK(measured(record_trace(path, 100, 4096, true, 2, 1, 30)) == 70);
  bool threw = false;
  try {
    record_trace(path, 100, 4096, true, 1, 0, 101);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
}

}  // namespace

int main() {
  struct Test { const char* name; std::function<void()> fn; };
  std::vector<Test> tests = {
      {"sequential WAF == 1", test_sequential_waf_is_one},
      {"shadow map, all policy combos", test_random_with_shadow_all_configs},
      {"TRIM", test_trim},
      {"FIFO matches Desnoyers model", test_fifo_matches_model},
      {"greedy <= FIFO", test_greedy_beats_fifo},
      {"too-small OP rejected", test_too_small_op_rejected},
      {"analytic model sanity", test_analytic_model_values},
      {"static wear leveling", test_static_wear_leveling},
      {"static WL without cold data", test_static_wl_without_cold_data},
      {"death times", test_death_times},
      {"replay == streaming run", test_replay_matches_run},
      {"oracle and FDP hints", test_oracle_and_hints},
      {"FDP with a trust check", test_fdp_trust},
      {"decision tree + ml placement", test_ml_placement},
      {"DRAM-less map cache", test_map_cache},
      {"power-loss L2P rebuild", test_power_loss_rebuild},
      {"write latency model", test_latency},
      {"JESD219 workload", test_jesd219},
      {"trace warmup", test_trace_warmup},
  };
  for (auto& t : tests) {
    int before = g_failed;
    std::printf("[ RUN  ] %s\n", t.name);
    try {
      t.fn();
    } catch (const std::exception& ex) {
      std::printf("    exception: %s\n", ex.what());
      ++g_failed;
    }
    std::printf("[ %s ] %s\n", g_failed == before ? " OK " : "FAIL", t.name);
  }
  std::printf("%s\n", g_failed ? "SOME TESTS FAILED" : "ALL TESTS PASSED");
  return g_failed ? 1 : 0;
}
