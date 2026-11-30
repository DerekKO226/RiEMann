"""Report figures for the Isaac Sim place evaluation (place_p_cloud_plan.md §17).

    pixi run python scripts/testing/plot_place_eval.py --out report/place_eval

Reads experiments/{exp}/place/eval_predictions_repeats.npz (eval_place.py -repeats N; falls back to the
single-run eval_predictions.npz) and the ground truth in data/{exp}/place/eval/{setting}/seed_XX.npz.
Writes PNG figures plus summary.csv (per setting: mean ± std over runs), per_scene.csv and per_run.csv.
Inference is stochastic (downsample_table), so every scene is evaluated once per run; fig4/fig6 show run 0.
Success = pos < 2 cm and rot < 15 deg (same as §17.1). Labels are English (no CJK font on this machine).
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, "scripts/data_gen")
import geometry as G  # noqa: E402

SETTINGS = ["training", "newpose", "instance", "distracting", "all"]
SET_LABEL = {"training": "Training", "newpose": "New pose", "instance": "New instance",
             "distracting": "Distractors", "all": "All"}
EXPS = [("mug", "Mug on rack"), ("plane", "Plane on shelf")]
POS_TH, ROT_TH = 2.0, 15.0

# reference palette (dataviz skill): categorical slots 1-2, status critical, chrome inks
C = {"mug": "#257de0", "plane": "#f47230", "fail": "#dc3c3d", "ok": "#257de0",
     "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2", "band": "#efefef"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": C["axis"], "axes.labelcolor": C["ink2"],
    "xtick.color": C["ink2"], "ytick.color": C["ink2"], "axes.titlecolor": C["ink"], "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": C["grid"],
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
    "savefig.bbox": "tight", "figure.facecolor": "white"})


def rot_deg(R1, R2):
    return float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1))))


def object_model(d):
    """(model points in the object frame, K = placement frame in the object frame) for an eval file.
    The object sits at T_label @ inv(K) when placed, and at ee_pose @ grasp_in_ee @ inv(K) while held."""
    if "mug_key" in d.files:
        m = G.MUGS[str(d["mug_key"])]
        V, F = G.mug_mesh(m)
        F = np.asarray(F)
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
        rng = np.random.default_rng(0)
        t = rng.choice(len(F), 3000, p=area / area.sum())
        u, v = rng.random((2, 3000))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        return a[t] + u[:, None] * (b[t] - a[t]) + v[:, None] * (c[t] - a[t]), G.mug_T_MH(m)
    p = G.PLANES[str(d["plane_key"])]
    return G.prims_surface_samples(G.plane_prims(p), 3000), G.plane_T_PS(p)


def apply(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def load(exp):
    rep = f"experiments/{exp}/place/eval_predictions_repeats.npz"
    if os.path.exists(rep):
        p = np.load(rep)
        keys, poses = p["keys"], p["poses"]                         # poses [runs, scenes, 4, 4]
    else:
        p = np.load(f"experiments/{exp}/place/eval_predictions.npz")
        keys, poses = p["keys"], p["poses"][None]
    scenes = []
    for k in keys:
        s, f = str(k).split("/")
        d = np.load(f"data/{exp}/place/eval/{s}/{f}", allow_pickle=True)
        T_obj = d["T_shelf"] if "T_shelf" in d.files else d["T_rack"]
        M, K = object_model(d)
        scenes.append(dict(setting=s, seed=f[:-4], file=f"data/{exp}/place/eval/{s}/{f}",
                           T_gt=G.make_T(d["axes"].reshape(3, 3).T, d["seg_center"]), M=M, K=K,
                           target_yaw_deg=float(np.degrees(np.arctan2(T_obj[1, 0], T_obj[0, 0])))))
    rows = []
    for run in range(len(poses)):                                   # run-major: run 0 comes first
        for sc, T in zip(scenes, poses[run]):
            T_gt, M, K = sc["T_gt"], sc["M"], sc["K"]
            rot = rot_deg(T[:3, :3], T_gt[:3, :3])
            add = np.linalg.norm(apply(T @ G.inv_T(K), M) - apply(T_gt @ G.inv_T(K), M), axis=1).mean() * 100
            r = dict(exp=exp, run=run, setting=sc["setting"], seed=sc["seed"], file=sc["file"],
                     pos_cm=float(np.linalg.norm(T[:3, 3] - T_gt[:3, 3]) * 100), rot_deg=rot,
                     rot_sym_deg=min(rot, rot_deg(T[:3, :3], T_gt[:3, :3] @ np.diag([-1, -1, 1.0]))),
                     target_yaw_deg=sc["target_yaw_deg"], T_pred=T, add_cm=float(add))
            r["success"] = r["pos_cm"] < POS_TH and r["rot_deg"] < ROT_TH
            rows.append(r)
    return rows


def n_runs(rows):
    return max(r["run"] for r in rows) + 1


def per_run(rows, setting, fn):
    """fn(list of rows of one run) for every run -> array [runs]."""
    return np.array([fn([r for r in rows if r["setting"] == setting and r["run"] == k]) for k in range(n_runs(rows))])


def fig_success(data, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(SETTINGS))
    w = 0.36
    for i, (exp, name) in enumerate(EXPS):
        rates = [100 * per_run(data[exp], s, lambda v: np.mean([r["success"] for r in v])) for s in SETTINGS]
        rate, sd = np.array([a.mean() for a in rates]), np.array([a.std() for a in rates])
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), rate, w, color=C[exp], label=name, zorder=2)
        ax.errorbar(x + (i - 0.5) * (w + 0.02), rate, yerr=sd, fmt="none", ecolor=C["ink"], elinewidth=1.1,
                    capsize=3, zorder=3)
        for b, v, e in zip(bars, rate, sd):
            if v < 99.95:                                         # inside the bar, vertical: neighbours never collide
                ax.text(b.get_x() + b.get_width() / 2, v - e - 3, f"{v:.1f}±{e:.1f}%", ha="center", va="top",
                        rotation=90, fontsize=8.5, color="white")
    ax.set_xticks(x, [SET_LABEL[s] for s in SETTINGS])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Success rate")
    ax.grid(axis="x", visible=False)
    nr = n_runs(data[EXPS[0][0]])
    ax.set_title(f"Place success rate per evaluation setting (20 scenes × {nr} runs)", loc="left")
    ax.text(0, -0.2, f"Success = position error < {POS_TH:g} cm and rotation error < {ROT_TH:g}°. Bar = mean over "
            f"{nr} runs, whisker = ±1 std. Unlabelled bars are 100% in every run.", transform=ax.transAxes,
            fontsize=8, color=C["ink2"])
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.06), ncol=2, borderaxespad=0)
    fig.savefig(os.path.join(out, "fig1_success_rate.png"))
    plt.close(fig)


def fig_errors(data, out):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    rng = np.random.default_rng(0)
    x = np.arange(len(SETTINGS))
    for ax, key, th, ylab, title in (
            (axs[0], "pos_cm", POS_TH, "Position error (cm, log scale)", "Position error"),
            (axs[1], "rot_deg", ROT_TH, "Rotation error (°)", "Rotation error")):
        for i, (exp, name) in enumerate(EXPS):
            for j, s in enumerate(SETTINGS):
                v = np.array([r[key] for r in data[exp] if r["setting"] == s])
                xs = j + (i - 0.5) * 0.38 + rng.uniform(-0.09, 0.09, len(v))
                ax.scatter(xs, v, s=7 if len(v) > 40 else 22, color=C[exp], alpha=0.45 if len(v) > 40 else 0.75,
                           linewidths=0, zorder=3,
                           label=name if j == 0 else None)
                ax.hlines(np.median(v), j + (i - 0.5) * 0.38 - 0.15, j + (i - 0.5) * 0.38 + 0.15,
                          color=C["ink"], lw=1.6, zorder=4)
        ax.axhline(th, color=C["ink2"], lw=1, ls="--", zorder=2)
        ax.set_xticks(x, [SET_LABEL[s] for s in SETTINGS], fontsize=9)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        if key == "pos_cm":
            ax.set_yscale("log")
            ax.set_ylim(0.005, 100)
            ax.text(4.45, th * 1.15, f"{th:g} cm", ha="right", va="bottom", fontsize=8, color=C["ink2"])
        else:
            ax.set_ylim(-5, 190)
            ax.set_yticks([0, 15, 45, 90, 135, 180])
            ax.text(4.45, th + 3, f"{th:g}°", ha="right", va="bottom", fontsize=8, color=C["ink2"])
            ax.annotate("180° yaw flips", xy=(1.19, 176), xytext=(2.0, 150), fontsize=8.5, color=C["ink"],
                        arrowprops=dict(arrowstyle="-", color=C["ink2"], lw=0.8))
    axs[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, borderaxespad=0)
    nr = n_runs(data[EXPS[0][0]])
    fig.text(0.01, -0.03, f"Each dot is one scene in one run (20 scenes × {nr} runs per setting); black bar = median; "
             "dashed line = success threshold.",
             fontsize=8, color=C["ink2"])
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_error_distribution.png"))
    plt.close(fig)


def fig_flip(data, out):
    rows = data["plane"]
    nr = n_runs(rows)
    scenes = {}
    for r in rows:
        sc = scenes.setdefault((r["setting"], r["seed"]), dict(yaw=r["target_yaw_deg"], fail=0, pos_fail=0))
        sc["fail"] += not r["success"]
        sc["pos_fail"] += r["pos_cm"] >= POS_TH
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.axvspan(-90, 90, color=C["band"], zorder=0)
    ax.text(0, nr * 1.08, "shelf yaw range seen in training demos", ha="center", fontsize=8, color=C["ink2"])
    v = list(scenes.values())
    ok = [s for s in v if s["fail"] == 0]
    bad = [s for s in v if s["fail"] > 0]
    ax.scatter([s["yaw"] for s in ok], [0] * len(ok), s=34, marker="o", color=C["ok"], alpha=0.8, linewidths=0,
               zorder=3, label=f"never failed ({len(ok)} scenes)")
    rot_only = [s for s in bad if s["pos_fail"] == 0]
    with_pos = [s for s in bad if s["pos_fail"] > 0]
    ax.scatter([s["yaw"] for s in rot_only], [s["fail"] for s in rot_only], s=52, marker="X", color=C["fail"],
               alpha=0.85, linewidths=0, zorder=3, label=f"failed, rotation error only ({len(rot_only)} scenes)")
    ax.scatter([s["yaw"] for s in with_pos], [s["fail"] for s in with_pos], s=46, marker="^", facecolors="white",
               edgecolors=C["fail"], linewidths=1.6, zorder=4,
               label=f"failed, incl. position error ≥ {POS_TH:g} cm ({len(with_pos)} scenes)")
    ax.set_xlim(-185, 185)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_ylim(-0.6, nr * 1.15)
    ax.set_yticks(range(0, nr + 1, max(1, nr // 5)))
    ax.set_xlabel("Shelf yaw in the scene (°)")
    ax.set_ylabel(f"Failed runs (of {nr})")
    ax.set_title(f"Plane on shelf: failures per scene vs. shelf orientation (100 scenes × {nr} runs)", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(os.path.join(out, "fig3_plane_flip_vs_yaw.png"))
    plt.close(fig)


def draw_pose(ax, T, ls, lw, L=0.06, dims=(0, 1)):
    i, j = dims
    for k, col in enumerate(("#ec4647", "#008a17")):          # x red, y green (top view: z is out of plane)
        e = T[:3, 3] + L * T[:3, k]
        ax.annotate("", xy=(e[i], e[j]), xytext=(T[i, 3], T[j, 3]),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, ls=ls, mutation_scale=12), zorder=5)


def fig_examples(data, out, picks):
    fig = plt.figure(figsize=(4.3 * len(picks), 8.4))
    for c, (exp, setting, seed, title) in enumerate(picks):
        r = next(r for r in data[exp] if r["setting"] == setting and r["seed"] == seed)
        d = np.load(r["file"], allow_pickle=True)
        xyz, rgb = d["xyz"], np.clip(d["rgb"], 0, 1)
        obj = np.abs(rgb - G.TABLE_RGB).sum(1) > 0.05            # drop the synthetic table for legibility
        T_gt = G.make_T(d["axes"].reshape(3, 3).T, d["seg_center"])
        T_pr = r["T_pred"]
        ax = fig.add_subplot(2, len(picks), c + 1, projection="3d")
        P = xyz[obj]
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=rgb[obj], s=1.2, linewidths=0, depthshade=False)
        for T, ls in ((T_gt, "-"), (T_pr, "--")):
            for k, col in enumerate(("#ec4647", "#008a17", "#257de0")):
                e = T[:3, 3] + 0.07 * T[:3, k]
                ax.plot([T[0, 3], e[0]], [T[1, 3], e[1]], [T[2, 3], e[2]], color=col, ls=ls, lw=2)
        lo, hi = P.min(0), P.max(0)
        mid, span = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(mid[0] - span, mid[0] + span)
        ax.set_ylim(mid[1] - span, mid[1] + span)
        ax.set_zlim(max(0, mid[2] - span), mid[2] + span)
        ax.view_init(elev=28, azim=-60)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.set_title(f"{title}\n{dict(EXPS)[exp]} · {SET_LABEL[setting]} · {seed}", fontsize=10, loc="left")
        ax2 = fig.add_subplot(2, len(picks), len(picks) + c + 1)
        m = obj & (np.linalg.norm(xyz[:, :2] - T_gt[:2, 3], axis=1) < 0.16)
        ax2.scatter(xyz[m, 0], xyz[m, 1], c=rgb[m], s=4, linewidths=0)
        draw_pose(ax2, T_gt, "-", 2.2)
        draw_pose(ax2, T_pr, "--", 1.6)
        ax2.set_xlim(T_gt[0, 3] - 0.16, T_gt[0, 3] + 0.16)
        ax2.set_ylim(T_gt[1, 3] - 0.16, T_gt[1, 3] + 0.16)
        ax2.set_aspect("equal")
        ax2.set_xlabel("x (m)")
        ax2.set_ylabel("y (m)")
        ax2.tick_params(labelsize=7)
        ax2.set_title(f"Top view, 16 cm around target\npos err {r['pos_cm']:.2f} cm · rot err {r['rot_deg']:.1f}°",
                      fontsize=9, loc="left")
    fig.text(0.01, 0.005, "Solid arrows = ground-truth placement frame, dashed = prediction. "
             "x axis red, y axis green, z axis blue (3D only). Synthetic table points removed.",
             fontsize=8.5, color=C["ink2"])
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(out, "fig4_qualitative_examples.png"))
    plt.close(fig)


GT_C, PR_C = "#00b894", "#f47230"   # reference palette slots 3 and 2 (pass all-pairs CVD checks together)


def fig_object_overlay(data, out, picks):
    """Object model drawn at the GT placement and at the predicted placement (standard 6D-pose overlay)."""
    fig = plt.figure(figsize=(4.4 * len(picks), 8.6))
    for c, (exp, setting, seed, title) in enumerate(picks):
        r = next(r for r in data[exp] if r["setting"] == setting and r["seed"] == seed)
        d = np.load(r["file"], allow_pickle=True)
        xyz, rgb = d["xyz"], np.clip(d["rgb"], 0, 1)
        M, K = object_model(d)
        T_gt = G.make_T(d["axes"].reshape(3, 3).T, d["seg_center"])
        held = apply(d["ee_pose"] @ d["grasp_in_ee"] @ G.inv_T(K), M)
        dist = np.min(np.linalg.norm(xyz[:, None] - held[None, ::4], axis=2), axis=1)
        env = (np.abs(rgb - G.TABLE_RGB).sum(1) > 0.05) & (dist > 0.012)     # drop table and the held object
        P_gt, P_pr = apply(T_gt @ G.inv_T(K), M), apply(r["T_pred"] @ G.inv_T(K), M)
        ctr = T_gt[:3, 3]
        for row, view in enumerate(("3d", "top")):
            if view == "3d":
                ax = fig.add_subplot(2, len(picks), c + 1, projection="3d")
                near = env & (np.linalg.norm(xyz - ctr, axis=1) < 0.35)
                ax.scatter(*xyz[near].T, s=1.0, color="#b0b0b0", linewidths=0, depthshade=False)
                ax.scatter(*P_gt.T, s=2.0, color=GT_C, alpha=0.6, linewidths=0, depthshade=False)
                ax.scatter(*P_pr.T, s=2.0, color=PR_C, alpha=0.6, linewidths=0, depthshade=False)
                allp = np.vstack([xyz[near], P_gt, P_pr])
                lo, hi = allp.min(0), allp.max(0)
                mid, span = (lo + hi) / 2, (hi - lo).max() / 2
                ax.set_xlim(mid[0] - span, mid[0] + span)
                ax.set_ylim(mid[1] - span, mid[1] + span)
                ax.set_zlim(max(0, mid[2] - span), mid[2] + span)
                ax.view_init(elev=30, azim=-55)
                for f in (ax.set_xticklabels, ax.set_yticklabels, ax.set_zticklabels):
                    f([])
                ax.set_title(f"{title}\n{dict(EXPS)[exp]} · {SET_LABEL[setting]} · {seed}", fontsize=10, loc="left")
            else:
                ax = fig.add_subplot(2, len(picks), len(picks) + c + 1)
                half = 0.2 if exp == "plane" else 0.12
                near = env & (np.abs(xyz[:, 0] - ctr[0]) < half) & (np.abs(xyz[:, 1] - ctr[1]) < half)
                ax.scatter(xyz[near, 0], xyz[near, 1], s=2, color="#c8c8c8", linewidths=0, zorder=1)
                ax.scatter(P_gt[:, 0], P_gt[:, 1], s=3, color=GT_C, alpha=0.55, linewidths=0, zorder=2,
                           label="Ground truth")
                ax.scatter(P_pr[:, 0], P_pr[:, 1], s=3, color=PR_C, alpha=0.55, linewidths=0, zorder=3,
                           label="Prediction")
                ax.set_xlim(ctr[0] - half, ctr[0] + half)
                ax.set_ylim(ctr[1] - half, ctr[1] + half)
                ax.set_aspect("equal")
                ax.grid(False)
                ax.tick_params(labelsize=7)
                ax.set_xlabel("x (m)", fontsize=8)
                ax.set_ylabel("y (m)", fontsize=8)
                ax.set_title(f"Top view · pos {r['pos_cm']:.2f} cm · rot {r['rot_deg']:.1f}° · ADD {r['add_cm']:.2f} cm",
                             fontsize=9, loc="left")
                if c == 0:
                    ax.legend(loc="upper left", markerscale=4, fontsize=8, frameon=True, framealpha=0.9)
    fig.text(0.01, 0.005, "Object model placed at the ground-truth pose (aqua) and at the predicted pose (orange); "
             "grey = scene (table and held object removed). ADD = mean distance between corresponding model points.",
             fontsize=8.5, color=C["ink2"])
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(out, "fig6_object_overlay.png"))
    plt.close(fig)


def write_tables(data, out):
    with open(os.path.join(out, "per_run.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["exp", "run", "setting", "seed", "pos_cm", "rot_deg", "rot_sym_deg", "target_yaw_deg", "add_cm",
                    "success"])
        for exp, _ in EXPS:
            for r in data[exp]:
                w.writerow([exp, r["run"], r["setting"], r["seed"], f"{r['pos_cm']:.3f}", f"{r['rot_deg']:.2f}",
                            f"{r['rot_sym_deg']:.2f}", f"{r['target_yaw_deg']:.1f}", f"{r['add_cm']:.3f}",
                            int(r["success"])])
    with open(os.path.join(out, "per_scene.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["exp", "setting", "seed", "runs", "pos_mean_cm", "pos_std_cm", "rot_mean_deg", "rot_std_deg",
                    "rot_sym_mean_deg", "add_mean_cm", "add_std_cm", "failed_runs", "target_yaw_deg"])
        for exp, _ in EXPS:
            keys = list(dict.fromkeys((r["setting"], r["seed"]) for r in data[exp]))
            for st, sd in keys:
                v = [r for r in data[exp] if r["setting"] == st and r["seed"] == sd]
                a = lambda k: np.array([r[k] for r in v])  # noqa: E731
                w.writerow([exp, st, sd, len(v), f"{a('pos_cm').mean():.3f}", f"{a('pos_cm').std():.3f}",
                            f"{a('rot_deg').mean():.2f}", f"{a('rot_deg').std():.2f}", f"{a('rot_sym_deg').mean():.2f}",
                            f"{a('add_cm').mean():.3f}", f"{a('add_cm').std():.3f}", int((~a('success')).sum()),
                            f"{v[0]['target_yaw_deg']:.1f}"])
    metrics = [("success_rate", lambda v: np.mean([r["success"] for r in v])),
               ("pos_mean_cm", lambda v: np.mean([r["pos_cm"] for r in v])),
               ("pos_median_cm", lambda v: np.median([r["pos_cm"] for r in v])),
               ("rot_mean_deg", lambda v: np.mean([r["rot_deg"] for r in v])),
               ("rot_median_deg", lambda v: np.median([r["rot_deg"] for r in v])),
               ("rot_sym_median_deg", lambda v: np.median([r["rot_sym_deg"] for r in v])),
               ("add_mean_cm", lambda v: np.mean([r["add_cm"] for r in v]))]
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["exp", "setting", "scenes", "runs"] + [f"{m}_{k}" for m, _ in metrics for k in ("mean", "std")])
        for exp, _ in EXPS:
            for s in SETTINGS:
                vals = []
                for _, fn in metrics:
                    a = per_run(data[exp], s, fn)
                    vals += [f"{a.mean():.4f}", f"{a.std():.4f}"]
                w.writerow([exp, s, len({r["seed"] for r in data[exp] if r["setting"] == s}), n_runs(data[exp])] + vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/place_eval")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = {exp: load(exp) for exp, _ in EXPS}
    fig_success(data, args.out)
    fig_errors(data, args.out)
    fig_flip(data, args.out)
    fig_examples(data, args.out, [("mug", "newpose", "seed_00", "Success"),
                                  ("plane", "newpose", "seed_00", "Success"),
                                  ("plane", "newpose", "seed_18", "Failure: 180° yaw flip")])
    fig_object_overlay(data, args.out, [("mug", "newpose", "seed_00", "Success"),
                                        ("plane", "newpose", "seed_00", "Success"),
                                        ("plane", "newpose", "seed_18", "Failure: 180° yaw flip")])
    write_tables(data, args.out)
    print("wrote", sorted(os.listdir(args.out)))


if __name__ == "__main__":
    main()
