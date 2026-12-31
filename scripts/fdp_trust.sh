#!/usr/bin/env bash
# FDP hints with a device-side trust check (--placement=fdp-trust) against
# SepBIT and plain FDP with GC regrouping (fdp-initial), on Zipf writes.
#   bash scripts/fdp_trust.sh [op] [warmup] [jobs]
# Hint quality: random noise 0..0.5 (that share of hints replaced by a random
# group) and coarse hints (only short vs. not). Mean WAF over 3 seeds.
# The warmup is long on purpose: the initial fill also follows the hints, and
# its effect on WAF takes many drive writes to fade.
# Output: results/fdp_trust/op<op>_w<warmup>.csv
#   gc,placement,trust_min,hints,waf,hint_followed_frac
set -euo pipefail
cd "$(dirname "$0")/.."
op=${1:-0.14}
warmup=${2:-15}
jobs=${3:-6}
out=results/fdp_trust
mkdir -p "$out"
make -s build/ftlsim
bin=$out/ftlsim.bin
cp build/ftlsim "$bin"
export bin op warmup
csv=$out/op${op}_w$warmup.csv

one() {  # gc placement trust_min hints -> one CSV row
  local gc=$1 p=$2 t=$3 h=$4 args="" s
  case $p in
    fdp-initial) args="--placement=fdp --fdp-gc=initial" ;;
    fdp-trust) args="--placement=fdp-trust --trust-min=$t" ;;
    *) args="--placement=$p" ;;
  esac
  case $h in
    -) ;;
    coarse) args="$args --hint-mode=coarse" ;;
    *) args="$args --hint-noise=$h" ;;
  esac
  for s in 1 2 3; do
    "$bin" --blocks=2048 --ppb=256 --op="$op" --warmup="$warmup" --writes=5 --workload=zipf \
        --gc="$gc" --seed=$s $args
  done | awk -v row="$gc,$p,$t,$h" -F': ' '
    /"waf"/ {w += $2; n++} /"hint_followed_frac"/ {f += $2; k++}
    END {if (n != 3) exit 1; printf "%s,%.3f,%s\n", row, w / n, k ? sprintf("%.3f", f / k) : "-"}'
}
export -f one

{
  for gc in greedy cost-benefit; do
    echo "$gc none - -"
    echo "$gc sepbit - -"
    for h in 0 0.1 0.2 0.3 0.5 coarse; do
      echo "$gc fdp-initial - $h"
      for t in 0.9 0.95 0.99; do echo "$gc fdp-trust $t $h"; done
    done
  done
} | xargs -P "$jobs" -n 4 bash -c 'set -o pipefail; one "$@"' _ | sort > "$csv.tmp"
{ echo "gc,placement,trust_min,hints,waf,hint_followed_frac"; cat "$csv.tmp"; } > "$csv"
rm "$csv.tmp"
cat "$csv"
