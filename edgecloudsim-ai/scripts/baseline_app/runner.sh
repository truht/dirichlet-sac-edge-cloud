#!/bin/sh
# runner.sh — Run exactly ONE iteration of one policy (BaselineMainApp no
# longer loops internally -- see its own class doc). Launch this 10 times
# per policy (10 different iteration_number values) in parallel processes
# to get the full iteration count, matching the old sample_app_ai3
# run_scenarios.sh convention and this project's per-process resource
# planning (one core per run).
#
# Arguments:
#   $1  simulation_out_folder
#   $2  policy            (GPU_LOAD_BASED | LATENCY_BASED | COMBINED | RANDOM)
#   $3  iteration_number

script_root_path="$(cd "$(dirname "$0")" && pwd)"
simulation_out_folder=$1
policy=$2
iteration_number=$3

scenario_out_folder="${simulation_out_folder}/${policy}"
console_log="${simulation_out_folder}/console_${policy}_ite${iteration_number}.log"

mkdir -p "$scenario_out_folder"
cd "$script_root_path"

java \
  -classpath "../../bin:../../lib/cloudsim-7.0.0-alpha.jar:../../lib/commons-math3-3.6.1.jar:../../lib/colt.jar" \
  edu.boun.edgecloudsim.applications.baseline_app.BaselineMainApp \
  config/default_config.properties \
  config/edge_devices.xml \
  config/applications.xml \
  "$scenario_out_folder" \
  "$policy" \
  "$iteration_number" \
  >> "$console_log" 2>&1

EXIT_CODE=$?
TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')

if [ $EXIT_CODE -eq 0 ]; then
    echo "$TIMESTAMP - ${policy} ite${iteration_number} OK" \
        >> "${simulation_out_folder}/progress.log"
else
    echo "$TIMESTAMP - ${policy} ite${iteration_number} FAIL (exit=$EXIT_CODE)" \
        >> "${simulation_out_folder}/progress.log"
fi
