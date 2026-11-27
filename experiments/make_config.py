#!/usr/bin/env python3
"""Generate the EdgeCloudSim configuration of one experiment group.

The base files are edgecloudsim-ai/scripts/drl_app/config/ (the production
900-device configuration). Only the values that differ between experiment
groups are rewritten; everything else (comments included) is copied verbatim.
Parameters per group are listed in experiments.csv.

Usage:
    python3 make_config.py --group prod-300 --out /path/to/config_dir
    python3 make_config.py --all --out /path/to/parent_dir     # one sub-dir per group
"""
import argparse, csv, re, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "edgecloudsim-ai" / "scripts" / "drl_app" / "config"

# (file, regex, template, csv column). Each pattern must match exactly once.
RULES = [
    ("edge_devices.xml", r"<depletion_factor>[0-9.]+</depletion_factor>", "<depletion_factor>{v}</depletion_factor>", "depletion_factor"),
    ("applications.xml", r"<gpu_flops>\d+</gpu_flops>", "<gpu_flops>{v}</gpu_flops>", "gpu_flops"),
    ("applications.xml", r"<task_length>\d+</task_length>", "<task_length>{v}</task_length>", "task_length"),
    ("applications.xml", r"<poisson_interarrival>[0-9.]+</poisson_interarrival>", "<poisson_interarrival>{v}</poisson_interarrival>", "poisson_interarrival"),
    ("default_config.properties", r"(?m)^wan_propagation_delay=.*$", "wan_propagation_delay={v}", "wan_propagation_delay"),
    ("default_config.properties", r"(?m)^lan_internal_delay=.*$", "lan_internal_delay={v}", "lan_internal_delay"),
    ("default_config.properties", r"(?m)^min_number_of_mobile_devices=.*$", "min_number_of_mobile_devices={v}", "devices"),
    ("default_config.properties", r"(?m)^max_number_of_mobile_devices=.*$", "max_number_of_mobile_devices={v}", "devices"),
]


def load_groups():
    with open(HERE / "experiments.csv", newline="") as f:
        return {r["group"]: r for r in csv.DictReader(f)}


def generate(row, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    texts = {p.name: p.read_text() for p in BASE.iterdir() if p.is_file()}
    for fname, pat, tmpl, col in RULES:
        new, n = re.subn(pat, lambda m: tmpl.format(v=row[col]), texts[fname])
        if n != 1:
            raise SystemExit(f"{fname}: pattern {pat!r} matched {n} times, expected 1")
        texts[fname] = new
    for name, text in texts.items():
        (out / name).write_text(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    groups = load_groups()
    if a.all:
        for g, row in groups.items():
            generate(row, Path(a.out) / g)
    elif a.group in groups:
        generate(groups[a.group], a.out)
    else:
        raise SystemExit("unknown group; choose from: " + ", ".join(groups))
    print("ok")
