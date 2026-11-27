#!/bin/bash
# baseline-neighbor 120-run matrix (5 device levels x 4 policies x 6 seeds).
# 2026-09-20 update:
#   - LIGHT-LOAD-FIRST priority (was heaviest-first): non-learning baseline has
#     no checkpoint of its own, so the LONGEST-running combos (2000 devices,
#     ~15-26 days each) were also the ones most exposed to losing weeks of
#     progress on an uncontrolled reboot (2 have already happened, ~6 days
#     apart). Running light levels first "banks" them safely within days;
#     total makespan for all 120 runs is longer this way, but worst-case loss
#     per incident is much smaller.
#   - Works WITH the new per-episode state files BaselineMainApp/
#     EdgeEnergyManager now write (<seedLabel>_state.txt, <seedLabel>_episode.txt)
#     -- only rotates a combo's console log on a GENUINELY fresh start (no
#     episode marker yet). If a marker exists (crash/reboot mid-run), the
#     relaunched process resumes from its saved episode+battery and this
#     script appends to the SAME log instead of destroying the history.
cd ~/ed-baseline-neighbor/EdgeCloud-AI/scripts/baseline_app
BASE=~/ed-baseline-neighbor/EdgeCloud-AI/sim_results
PROGRESS=~/bpn_logs/progress.log
mkdir -p ~/bpn_logs
MAX_CONCURRENT=60
MAX_EPISODES=400

LEVELS="300 600 900 1200 2000"
POLICIES="GPU_LOAD_BASED LATENCY_BASED COMBINED RANDOM"
SEEDS="1 2 3 4 5 6"

launch_one() {
  local n=$1 policy=$2 seed=$3
  local OUT="$BASE/baseline_${n}"
  local cfg="config/default_config_${n}.properties"
  [ "$n" = "600" ] && cfg="config/default_config.properties"
  local edgexml="config/edge_devices_${n}.xml"
  local seedLabel="${policy}-seed${seed}"
  mkdir -p "$OUT"
  local console_log="${OUT}/console_${policy}_seed${seed}.log"
  local episode_marker="${OUT}/${seedLabel}_episode.txt"
  if [ ! -f "$episode_marker" ]; then
    # genuinely fresh combo (no saved progress) -- rotate any stale/partial
    # log left over from an old broken attempt, same as before.
    [ -f "$console_log" ] && mv "$console_log" "${console_log}.stale-$(date +%s)"
  fi
  # note: NOT rotating when episode_marker exists -- that combo resumes from
  # saved state, and the console log should continue seamlessly (append).
  ( java -classpath "../../bin:../../lib/cloudsim-7.0.0-alpha.jar:../../lib/commons-math3-3.6.1.jar:../../lib/colt.jar" \
    edu.boun.edgecloudsim.applications.baseline_app.BaselineMainApp \
    "$cfg" "$edgexml" config/applications.xml \
    "$OUT" "$policy" "$seed" "$MAX_EPISODES" >> "$console_log" 2>&1
    rc=$?
    echo "$(date '+%Y-%m-%d %H:%M:%S') - level=$n $policy seed=$seed DONE (exit=$rc)" >> "$PROGRESS"
  ) &
}

echo "$(date '+%Y-%m-%d %H:%M:%S') === orchestrator STARTED (baseline-neighbor, light-load-first, resume-capable) ===" >> "$PROGRESS"

for n in $LEVELS; do
  for policy in $POLICIES; do
    for seed in $SEEDS; do
      if grep -qF "level=$n $policy seed=$seed DONE (exit=0)" "$PROGRESS" 2>/dev/null; then
        continue
      fi
      while [ "$(pgrep -f 'BaselineMainApp' | wc -l)" -ge "$MAX_CONCURRENT" ]; do
        sleep 20
      done
      launch_one "$n" "$policy" "$seed"
      sleep 1
    done
  done
done

wait
echo "$(date '+%Y-%m-%d %H:%M:%S') === ALL 120 RUNS LAUNCHED AND FINISHED ===" >> "$PROGRESS"
