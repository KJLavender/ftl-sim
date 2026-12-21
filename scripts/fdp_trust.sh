#!/bin/bash
# FDP hints with a device-side trust check (--placement=fdp-trust) against
# SepBIT and plain FDP with GC regrouping (fdp-initial), on Zipf at 14% OP.
# Hint quality: random noise 0..0.5 (that share of hints replaced by a random
# group) and coarse hints (only short vs. not). Mean WAF over 3 seeds.
# Output: gc,placement:hints,waf,hint_followed_frac
set -euo pipefail
cd "$(dirname "$0")/.."
B="./build/ftlsim --blocks=2048 --ppb=256 --op=0.14 --warmup=3 --writes=5 --workload=zipf"

run() {  # name gc args...
  local name=$1 gc=$2; shift 2
  local w="" f="" out
  for s in 1 2 3; do
    out=$($B --gc="$gc" --seed=$s "$@")
    w="$w $(echo "$out" | grep -o '"waf": *[0-9.]*' | grep -o '[0-9.]*$')"
    f="$(echo "$out" | grep -o '"hint_followed_frac": *[0-9.]*' | grep -o '[0-9.]*$' || true)"
  done
  echo "$gc $name $w ${f:--}" | awk '{printf "%s,%s,%.3f,%s\n",$1,$2,($3+$4+$5)/3,$6}'
}

echo "gc,placement,waf,hint_followed_frac"
for gc in greedy cost-benefit; do
  run sepbit "$gc" --placement=sepbit
  for nz in 0 0.1 0.2 0.3 0.5 coarse; do
    if [ "$nz" = coarse ]; then h="--hint-mode=coarse"; else h="--hint-noise=$nz"; fi
    run "fdp-initial:$nz" "$gc" --placement=fdp --fdp-gc=initial $h
    for t in 0.9 0.95 0.99; do
      run "trust$t:$nz" "$gc" --placement=fdp-trust --trust-min=$t $h
    done
  done
done
