"""Animated GIF of the full rescue stack visiting many survivors on one site.

Usage: python scripts/figures/render_gif.py [--seed SEED] [--variant full] [--sigma-meas 0.5]
                                            [--stride 15] [--fps 20] [--out figures/rescue_demo.gif]

Runs one closed-loop episode of the 10 Hz stack (belief search + MPC approach + CBF filter) and animates it:
the robot and its trail, a 1 m keep-out ring around every survivor still waiting, the drone's noisy detections
(dashed 2-sigma circles), the robot's sensor range, and a burst when a survivor is reached. Survivors are
drawn by triage class (colour and marker shape) and turn into grey ticks once rescued.

Without --seed, seeds 0..--search-max are tried and the first site with at least --min-survivors survivors,
all rescued, is used, so the GIF shows a full multi-target run. Per-step robot and survivor positions are
recorded by wrapping the simulator's step functions from outside; nothing in rescue/ is modified.
Needs only the packages in requirements.txt (matplotlib, numpy; Pillow comes with matplotlib).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from render_site import CLASS_STYLE, HALO, INK, MUTED, SURFACE, draw_detections, draw_regions   # noqa: E402

from rescue import ctrl_sim                                                    # noqa: E402
from rescue.ctrl_behavior import make_site                                     # noqa: E402
from rescue.drone_prior import PriorConfig, generate_detections                # noqa: E402
from rescue.interfaces import Priority                                         # noqa: E402
from rescue.stack import VARIANTS                                              # noqa: E402

DT = 0.1
SENSOR_RADIUS = 10.0
KEEPOUT = ctrl_sim.D_CLEAR_EVAL
ROBOT = "#1f6fb4"
RESCUED = "#8a8985"
BURST_FRAMES = 6


def rollout(site, variant, seed, sigma_meas):
    """Run one episode; return (log, robot [N,2], survivors [N,S,2])."""
    robot, surv = [], []
    real_surv, real_step = ctrl_sim.step_survivors, ctrl_sim.step_unicycle

    def step_survivors(site_, spos, *a, **k):
        out = real_surv(site_, spos, *a, **k)
        surv.append(np.array([spos[s.id] for s in site_.survivors]))
        return out

    def step_unicycle(*a, **k):
        out = real_step(*a, **k)
        robot.append(np.array(out[0], float))
        return out

    ctrl_sim.step_survivors, ctrl_sim.step_unicycle = step_survivors, step_unicycle
    try:
        log = ctrl_sim.run_episode_ctrl(site, PriorConfig(), VARIANTS[variant], seed, variant,
                                        sigma_meas=sigma_meas, sensor_radius=SENSOR_RADIUS, dt=DT)
    finally:
        ctrl_sim.step_survivors, ctrl_sim.step_unicycle = real_surv, real_step
    n = min(len(robot), len(surv))
    return log, np.array(robot[:n]), np.array(surv[:n])


def pick_site(variant, sigma_meas, min_survivors, search_max):
    """First seed whose site has enough survivors and where every one is rescued."""
    for seed in range(search_max + 1):
        site = make_site(seed)
        if len(site.survivors) < min_survivors:
            continue
        log, robot, surv = rollout(site, variant, seed, sigma_meas)
        if len(log.rescue_times) == len(site.survivors):
            print(f"seed {seed}: {len(site.survivors)} survivors, all rescued in {log.rescue_times and max(log.rescue_times.values()):.0f} s")
            return seed, site, (log, robot, surv)
        print(f"seed {seed}: {len(log.rescue_times)}/{len(site.survivors)} rescued, skipping")
    raise SystemExit("no suitable seed found; raise --search-max or lower --min-survivors")


def render(site, seed, result, sigma_meas, stride, fps, out):
    log, robot, surv = result
    n = len(robot)
    ids = [s.id for s in site.survivors]
    prio = {s.id: s.priority for s in site.survivors}
    rescue_step = {sid: min(n - 1, int(round(t / DT)) - 1) for sid, t in log.rescue_times.items()}
    rng = np.random.default_rng(seed)
    dets = generate_detections(site, PriorConfig(), rng)        # same stream as the episode's drone prior
    sigma_prior = PriorConfig().sigma_pos

    steps = list(range(0, n, stride))
    if steps[-1] != n - 1:
        steps.append(n - 1)
    steps += [n - 1] * int(1.5 * fps)                           # hold the final frame

    fig, ax = plt.subplots(figsize=(6.4, 6.9), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    frames = []
    last_burst = {}
    for k, i in enumerate(steps):
        ax.clear()
        ax.set_facecolor(SURFACE)
        x0, y0, x1, y1 = site.bounds
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
        ax.tick_params(colors=MUTED, labelsize=7)
        for sp in ax.spines.values():
            sp.set_color(MUTED)
        draw_regions(ax, site)
        draw_detections(ax, dets, sigma_prior)

        done = [sid for sid in ids if rescue_step.get(sid, n + 1) <= i]
        for j, sid in enumerate(ids):
            p = surv[min(i, len(surv) - 1), j]
            color, marker, _ = CLASS_STYLE[prio[sid]]
            if sid in done:
                ax.plot(*p, marker="$\\checkmark$", ms=11, color=RESCUED, zorder=6)
                if sid not in last_burst:
                    last_burst[sid] = k
                age = k - last_burst[sid]
                if age < BURST_FRAMES:
                    ax.add_patch(Circle(p, 1.5 + 1.4 * age, fill=False, edgecolor=color,
                                        lw=2.0 * (1 - age / BURST_FRAMES) + 0.3, zorder=7))
            else:
                ax.add_patch(Circle(p, KEEPOUT, fill=False, edgecolor=color, ls=":", lw=1.0, zorder=4))
                ax.plot(*p, marker=marker, ms=8, color=color, mec=INK, mew=0.8, zorder=6)

        trail = robot[:i + 1]
        ax.plot(trail[:, 0], trail[:, 1], color=ROBOT, lw=1.6, alpha=0.75, zorder=8)
        pos = robot[i]
        ax.add_patch(Circle(pos, SENSOR_RADIUS, fill=False, edgecolor=ROBOT, lw=0.7, alpha=0.4, zorder=5))
        back = robot[max(0, i - 8)]
        h = pos - back
        if np.hypot(*h) > 1e-6:
            h = h / np.hypot(*h)
            ax.annotate("", xy=pos + 1.2 * h, xytext=pos - 0.6 * h, zorder=10,
                        arrowprops=dict(arrowstyle="-|>", color=ROBOT, lw=2.4, mutation_scale=14))
        ax.plot(*pos, marker="o", ms=7, color=ROBOT, mec="white", mew=1.0, zorder=11)

        ax.set_title(f"t = {i * DT:5.0f} s     rescued {len(done)} / {len(ids)}", color=INK,
                     fontsize=12, loc="left", pad=8)
        handles = [Line2D([], [], marker=m, ls="", color=c, mec=INK, mew=0.6, label=l)
                   for c, m, l in CLASS_STYLE.values()]
        handles += [Line2D([], [], marker="$\\checkmark$", ls="", color=RESCUED, label="rescued"),
                    Line2D([], [], marker="x", ls="", color=MUTED, label="drone detection"),
                    Line2D([], [], ls=":", color=MUTED, label=f"{KEEPOUT:g} m keep-out")]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=3, fontsize=7.5,
                  frameon=False, labelcolor=MUTED)
        fig.subplots_adjust(left=0.07, right=0.97, top=0.94, bottom=0.14)

        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    plt.close(fig)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=int(1000 / fps), loop=0, optimize=True)
    print(f"wrote {out} ({len(frames)} frames, {os.path.getsize(out) / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=None, help="site/episode seed (default: search for a good one)")
    ap.add_argument("--variant", default="full", choices=sorted(VARIANTS))
    ap.add_argument("--sigma-meas", type=float, default=0.5, help="onboard localization noise (m)")
    ap.add_argument("--min-survivors", type=int, default=6)
    ap.add_argument("--search-max", type=int, default=40)
    ap.add_argument("--stride", type=int, default=15, help="simulator steps (0.1 s) per frame")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--out", default="figures/rescue_demo.gif")
    a = ap.parse_args()

    if a.seed is None:
        seed, site, result = pick_site(a.variant, a.sigma_meas, a.min_survivors, a.search_max)
    else:
        seed, site = a.seed, make_site(a.seed)
        result = rollout(site, a.variant, seed, a.sigma_meas)
        print(f"seed {seed}: {len(result[0].rescue_times)}/{len(site.survivors)} rescued")
    render(site, seed, result, a.sigma_meas, a.stride, a.fps, a.out)


if __name__ == "__main__":
    main()
