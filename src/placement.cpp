#include "placement.h"

#include "predictor.h"

#include <stdexcept>

namespace ftl {

void WriteCountPlacement::init(uint64_t logical_pages) {
  count_.assign(logical_pages, 0);
  decay_period_ = logical_pages;  // halve all counters once per capacity written
  next_decay_ = decay_period_;
}

int WriteCountPlacement::host_stream(const HostWrite& w) {
  if (w.now >= next_decay_) {
    for (auto& c : count_) c >>= 1;
    next_decay_ = w.now + decay_period_;
  }
  if (count_[w.lpn] < 255) ++count_[w.lpn];
  return count_[w.lpn] >= threshold_ ? 0 : 1;
}

std::string SepBitPlacement::name() const {
  if (splits_.empty()) return "sepbit";
  if (splits_ == std::vector<double>{4, 16}) return "sepbit4";
  return "sepbit-split";
}

int SepBitPlacement::ell_group(double lifetime, double ell, const std::vector<double>& splits) {
  if (lifetime < ell) return 0;
  int g = 1;
  for (double s : splits) {
    if (lifetime >= s * ell) ++g;
  }
  return g;
}

int SepBitPlacement::host_stream(const HostWrite& w) {
  if (w.prev_write_time == kNever) return host_groups_ - 1;  // no lifespan known
  return ell_group(static_cast<double>(w.now - w.prev_write_time), ell_, splits_);
}

int SepBitPlacement::gc_stream(Lpn, Time now, Time data_time, int victim_stream) {
  const int gc = host_groups_;  // first GC stream
  if (victim_stream == 0) return gc;
  double age = static_cast<double>(now - data_time);
  if (age < 4 * ell_) return gc + 1;
  if (age < 16 * ell_) return gc + 2;
  return gc + 3;
}

void SepBitPlacement::on_victim(int victim_stream, Time open_time, Time now) {
  if (victim_stream != 0) return;
  Time lifespan = now - open_time;
  lifespans_.push_back(lifespan);
  lifespan_sum_ += lifespan;
  if (lifespans_.size() > kWindow) {
    lifespan_sum_ -= lifespans_.front();
    lifespans_.pop_front();
  }
  ell_ = static_cast<double>(lifespan_sum_) / lifespans_.size();
}

int lifetime_class(Time lifetime, uint64_t capacity) {
  if (lifetime == kNever) return kLifetimeClasses - 1;
  const double c = static_cast<double>(capacity);
  const double l = static_cast<double>(lifetime);
  if (l < c / 8) return 0;
  if (l < c / 2) return 1;
  if (l < 2 * c) return 2;
  if (l < 8 * c) return 3;
  return 4;
}

int gc_age_stream(Time now, Time data_time, uint64_t capacity) {
  const double age = static_cast<double>(now - data_time);
  const double c = static_cast<double>(capacity);
  if (age < c / 2) return kLifetimeClasses;
  if (age < 2 * c) return kLifetimeClasses + 1;
  return kLifetimeClasses + 2;
}

int OraclePlacement::remaining_class(Time written, Time now) const {
  Time death = (*death_)[written];
  if (death == kNever) return kLifetimeClasses - 1;
  return lifetime_class(death > now ? death - now : 0, capacity_);
}

int OraclePlacement::host_stream(const HostWrite& w) {
  return remaining_class(w.now, w.now);
}

int OraclePlacement::gc_stream(Lpn, Time now, Time data_time, int) {
  return remaining_class(data_time, now);
}

FdpPlacement::FdpPlacement(std::shared_ptr<const DeathTimes> death, uint64_t capacity,
                           double noise, const std::string& mode, bool persistent,
                           uint64_t seed)
    : death_(std::move(death)),
      capacity_(capacity),
      noise_(noise),
      persistent_(persistent),
      rng_(seed) {
  if (mode != "random" && mode != "coarse") {
    throw std::invalid_argument("hint mode must be random or coarse");
  }
  coarse_ = mode == "coarse";
}

int FdpPlacement::host_stream(const HostWrite& w) {
  Time death = (*death_)[w.now];
  int truth = lifetime_class(death == kNever ? kNever : death - w.now, capacity_);
  if (coarse_) truth = truth <= 1 ? 0 : kLifetimeClasses - 1;
  if (std::uniform_real_distribution<double>(0.0, 1.0)(rng_) >= noise_) return truth;
  return std::uniform_int_distribution<int>(0, kLifetimeClasses - 1)(rng_);
}

int FdpPlacement::gc_stream(Lpn, Time now, Time data_time, int victim_stream) {
  if (persistent_) return victim_stream;
  return gc_age_stream(now, data_time, capacity_);
}

FdpTrustPlacement::FdpTrustPlacement(std::shared_ptr<const DeathTimes> death,
                                     uint64_t capacity, double noise,
                                     const std::string& mode, double trust_min,
                                     uint64_t seed)
    : fdp_(std::move(death), capacity, noise, mode, false, seed),
      capacity_(capacity),
      coarse_(mode == "coarse"),
      trust_min_(trust_min) {}

void FdpTrustPlacement::init(uint64_t logical_pages) {
  hint_.assign(logical_pages, kNoHint);
}

int FdpTrustPlacement::expected(int lifetime_cls) const {
  if (coarse_) return lifetime_cls <= 1 ? 0 : kLifetimeClasses - 1;
  return lifetime_cls;
}

void FdpTrustPlacement::score(int group, bool hit) {
  total_[group] += 1;
  hits_[group] += hit ? 1 : 0;
  ++events_[group];
  if (total_[group] >= kTrustWindow) {
    total_[group] /= 2;
    hits_[group] /= 2;
  }
}

bool FdpTrustPlacement::trusted(int group) const {
  // Believe the host until there is evidence (FDP's default). Doubting first
  // was tried: it protects SepBIT's floor but sends the initial fill to the
  // wrong blocks, and perfect hints went from 1.81 to 2.99 (greedy, Zipf).
  if (events_[group] < kMinEvidence) return true;
  return hits_[group] >= trust_min_ * total_[group];
}

double FdpTrustPlacement::hit_rate(int group) const {
  return total_[group] > 0 ? hits_[group] / total_[group] : -1.0;
}

int FdpTrustPlacement::host_stream(const HostWrite& w) {
  uint8_t& last = hint_[w.lpn];
  if (last != kNoHint && w.prev_write_time != kNever) {
    const int truth = lifetime_class(w.now - w.prev_write_time, capacity_);
    score(last, expected(truth) == last);
  }
  const int hint = fdp_.host_stream(w);
  last = static_cast<uint8_t>(hint);
  if (trusted(hint)) {
    ++followed_;
    return hint;
  }
  ++fell_back_;
  return kLifetimeClasses + sep_.host_stream(w);  // SepBIT class 0 or 1
}

int FdpTrustPlacement::gc_stream(Lpn lpn, Time now, Time data_time, int victim_stream) {
  uint8_t& h = hint_[lpn];
  // Still alive past the hint's upper bound: the hint was too short.
  if (h != kNoHint && expected(lifetime_class(now - data_time, capacity_)) > h) {
    score(h, false);
    h = kNoHint;  // judged; its overwrite gives no second vote
  }
  const bool from_short = victim_stream == 0 || victim_stream == kLifetimeClasses;
  // SepBIT (2 host groups) numbers its GC classes 2..5.
  return kLifetimeClasses + 2 + (sep_.gc_stream(lpn, now, data_time, from_short ? 0 : 1) - 2);
}

void FdpTrustPlacement::on_victim(int victim_stream, Time open_time, Time now) {
  const bool from_short = victim_stream == 0 || victim_stream == kLifetimeClasses;
  if (from_short) sep_.on_victim(0, open_time, now);
}

bool placement_needs_future(const std::string& name) {
  return name == "oracle" || name == "fdp" || name == "fdp-trust";
}

std::unique_ptr<Placement> make_placement(const std::string& name,
                                          const PlacementOptions& opt) {
  if (placement_needs_future(name) && !opt.death) {
    throw std::invalid_argument(name + " placement needs recorded death times");
  }
  if (name == "none") return std::make_unique<NoPlacement>();
  if (name == "sepgc") return std::make_unique<SepGcPlacement>();
  if (name == "wcount") return std::make_unique<WriteCountPlacement>();
  if (name == "sepbit") return std::make_unique<SepBitPlacement>();
  if (name == "sepbit4") return std::make_unique<SepBitPlacement>(std::vector<double>{4, 16});
  if (name == "sepbit-split") return std::make_unique<SepBitPlacement>(opt.ell_splits);
  if (name == "oracle") return std::make_unique<OraclePlacement>(opt.death, opt.logical_pages);
  if (name == "fdp") {
    return std::make_unique<FdpPlacement>(opt.death, opt.logical_pages, opt.hint_noise,
                                          opt.hint_mode, opt.fdp_persistent, opt.seed);
  }
  if (name == "fdp-trust") {
    return std::make_unique<FdpTrustPlacement>(opt.death, opt.logical_pages, opt.hint_noise,
                                               opt.hint_mode, opt.trust_min, opt.seed);
  }
  if (name == "ml") {
    if (opt.model_path.empty()) throw std::invalid_argument("ml placement needs --model");
    auto ml = std::make_unique<MlPlacement>(opt.model_path, opt.ml_gc, opt.ell_splits);
    if (opt.ml_gc_rule != "sepbit" && opt.ml_gc_rule != "model") {
      throw std::invalid_argument("--ml-gc-rule must be sepbit or model");
    }
    ml->set_model_gc(opt.ml_gc_rule == "model");
    return ml;
  }
  throw std::invalid_argument("unknown placement: " + name);
}

}  // namespace ftl
