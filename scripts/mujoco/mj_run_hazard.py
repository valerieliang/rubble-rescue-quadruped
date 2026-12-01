"""Hazard ground on the MuJoCo Go2: what happens when the planner does not avoid hazards?

Usage (repo root):  PYTHONPATH=. python scripts/mujoco/mj_run_hazard.py [n_sites] [workers]

The stack normally routes around hazard rectangles (the planner and MPC both penalise them), so the
robot never walks on the 10 cm hazard cells that the rough policy still crosses poorly (Table 19).
This is the stress test: ``hazard_aware_planner=False`` makes the planner and MPC ignore hazards, so the
robot is sent straight through them unless the CBF filter holds it out. Rough policy, rubble heightfield
(hazard cells are physical), plus the unicycle for the same sites; both with and without the filter.

Writes runs/mj_hazard.csv and prints a summary.
"""
import os
import sys

import numpy as np

from rescue.ctrl_experiments import make_jobs, run_jobs, save_rows, usable_seeds

ROUGH = os.path.abspath("sim/go2/policy_rough.onnx")


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else None
    os.makedirs("runs", exist_ok=True)
    seeds = usable_seeds(n)
    jobs = []
    jobs += make_jobs(seeds, ["full", "no_cbf"], label="unicycle_blind", plant=["unicycle"], hazard_aware_planner=[False])
    jobs += make_jobs(seeds, ["full", "no_cbf"], label="go2_rubble_blind", plant=["mujoco_rubble"], policy=[ROUGH],
                      hazard_aware_planner=[False])
    print(f"{len(jobs)} episodes ...", flush=True)
    rows = run_jobs(jobs, workers)
    save_rows(rows, "runs/mj_hazard.csv")

    print(f"\n{'setting':18s} {'variant':7s} {'n':>3s} {'score':>6s} {'rescued':>8s} {'clear viol':>11s} "
          f"{'haz entry':>10s} {'haz steps':>10s} {'min clear (m)':>14s} {'falls':>5s}")
    for label in dict.fromkeys(r["label"] for r in rows):
        for variant in ("full", "no_cbf"):
            r = [x for x in rows if x["label"] == label and x["variant"] == variant]
            if not r:
                continue
            m = lambda k: float(np.mean([x[k] for x in r]))
            print(f"{label:18s} {variant:7s} {len(r):3d} {m('norm_class'):6.3f} {m('rescue_rate'):8.2f} "
                  f"{m('any_clear_viol'):11.2f} {m('any_haz_viol'):10.2f} {m('haz_viol_steps'):10.1f} "
                  f"{min(x['min_clearance'] for x in r):14.2f} {sum(x['fell'] for x in r):5d}")


if __name__ == "__main__":
    main()
