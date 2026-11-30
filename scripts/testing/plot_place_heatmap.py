"""Heatmap overlays (prediction vs ground truth) for the place qualitative examples (fig4 companion).

    pixi run python scripts/testing/plot_place_heatmap.py --out report/place_eval

Re-runs SegNet / ManiNet on selected eval scenes (GPU, one pass with torch seed 0, so the heatmaps and the
drawn pose come from the same random table subsample of downsample_table; the pose can differ slightly
from eval_predictions.npz) and draws, per scene (one row):
  1. SegNet saliency (softmax weights) over the whole scene, with the ManiNet crop sphere
  2. ManiNet position heatmap inside the crop, top view, overlaid with the GT heatmap
     (Gaussian, sigma 1.5 cm around the GT position, as in SE3ManiNet draw_pcd) as 1/2-sigma rings
  3. the same overlay, side view
  4. per-point orientation feature vs GT: cos(feature x-axis, GT x-axis); the prediction averages the
     features within feature_point_radius of the predicted position (dashed ring)
The training loss is MSE on the pose only; the GT heatmap is a visual reference, not a training target.
"""
import argparse
import os
import sys

sys.path.append(".")
sys.path.append("scripts/testing")
sys.path.insert(0, "scripts/data_gen")
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import geometry as G  # noqa: E402
from infer import load_policies  # noqa: E402
from utils.utils import modified_gram_schmidt  # noqa: E402
from plot_place_eval import C, SET_LABEL, rot_deg  # noqa: E402  (also applies the shared rcParams)
from utils.data_utils import downsample_table, seg_pointcloud  # noqa: E402

SIGMA = 0.015
EXAMPLES = [("mug", "newpose", "seed_00", "Success"),
            ("plane", "newpose", "seed_00", "Success"),
            ("plane", "newpose", "seed_18", "Failure: 180° yaw flip")]
NAME = {"mug": "Mug on rack", "plane": "Plane on shelf"}
GT_COL, PRED_COL = "#257de0", "#191919"


def run(cfgs, xyz, rgb):
    cfg_seg, cfg_mani, seg, mani = cfgs
    dev = cfg_seg.device
    np_ = lambda t: t.detach().cpu().numpy()  # noqa: E731
    torch.manual_seed(0)        # downsample_table keeps a random subset of table points
    d = downsample_table({"xyz": torch.tensor(xyz).float().to(dev), "rgb": torch.tensor(rgb).float().to(dev)})
    x, c = d["xyz"], d["rgb"]
    h = dict(bg_xyz=np_(x), crop_r=cfg_mani.distance_threshold, feat_r=cfg_mani.feature_point_radius)
    with torch.no_grad():
        o = seg.backbone({"xyz": [x], "rgb": [c], "feature": [c]})
        w_seg = torch.softmax(o["feature"][0].reshape(-1), 0)
        ref = (o["xyz"][0] * w_seg[:, None]).sum(0)
        h.update(seg_xyz=np_(o["xyz"][0]), seg_w=np_(w_seg), ref=np_(ref))
        del o
        torch.cuda.empty_cache()
        crop = seg_pointcloud(x, c, ref, distance=cfg_mani.distance_threshold)
        inp = {"xyz": [crop["xyz"]], "rgb": [crop["rgb"]], "feature": [crop["rgb"]]}
        po = mani.pos_net(inp)
        w_pos = torch.softmax(po["feature"][0].reshape(-1), 0)
        pos = (po["xyz"][0] * w_pos[:, None]).sum(0)
        h.update(pos_xyz=np_(po["xyz"][0]), pos_w=np_(w_pos))
        del po
        torch.cuda.empty_cache()
        oo = mani.ori_net(inp)
        f = oo["feature"][0]
        # orientation exactly as SE3ManiNet.forward + infer.predict: pool within feature_point_radius, Gram-Schmidt
        near = torch.norm(oo["xyz"][0] - pos, dim=1) < cfg_mani.feature_point_radius
        o9 = f[near].mean(0) if near.any() else (f * w_pos[:, None]).sum(0)
        o9 = torch.cat([v / (v.norm() + 1e-8) for v in o9.reshape(3, 3)])
        R = modified_gram_schmidt(o9.reshape(-1, 3).T, to_cuda=True)
        h.update(ori_xyz=np_(oo["xyz"][0]), ori_x=np_(f[:, :3]), pos=np_(pos), R=np_(R))
        del oo
        torch.cuda.empty_cache()
    return h


W_MIN = 1e-3     # weights below this fraction of the maximum are drawn as plain grey context


def heat_scatter(ax, P, w, i, j, cmap="Reds", s=7):
    """w normalised to max 1; log colour scale so the tail of the softmax stays visible."""
    from matplotlib.colors import LogNorm
    cold = w < W_MIN
    ax.scatter(P[cold, i], P[cold, j], s=s * 0.5, color="#d9d9d9", linewidths=0, zorder=2)
    o = np.where(~cold)[0][np.argsort(w[~cold])]            # hot points drawn last
    return ax.scatter(P[o, i], P[o, j], c=w[o], cmap=cmap, norm=LogNorm(W_MIN, 1), s=s * 1.6, linewidths=0, zorder=3)


def rings(ax, ctr, i, j, r, col, ls, lw=1.3, label=None):
    for k, rr in enumerate(r):
        ax.add_patch(plt.Circle((ctr[i], ctr[j]), rr, fill=False, ec=col, ls=ls, lw=lw, zorder=6,
                                label=label if k == 0 else None))


def arrows(ax, T, i, j, ls, L=0.05):
    for k, col in enumerate(("#ec4647", "#008a17")):
        e = T[:3, 3] + L * T[:3, k]
        ax.annotate("", xy=(e[i], e[j]), xytext=(T[i, 3], T[j, 3]), zorder=7,
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=1.8, ls=ls, mutation_scale=11))


def frame(ax, ctr, i, j, half, xl, yl):
    ax.set_xlim(ctr[i] - half, ctr[i] + half)
    ax.set_ylim(ctr[j] - half, ctr[j] + half)
    ax.set_aspect("equal")
    ax.set_xlabel(xl, fontsize=8)
    ax.set_ylabel(yl, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="report/place_eval")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cache = {}
    fig, axs = plt.subplots(len(EXAMPLES), 4, figsize=(18, 4.6 * len(EXAMPLES)))
    for r, (exp, setting, seed, verdict) in enumerate(EXAMPLES):
        if exp not in cache:
            cache[exp] = load_policies(exp, "place")
        d = np.load(f"data/{exp}/place/eval/{setting}/{seed}.npz", allow_pickle=True)
        h = run(cache[exp], d["xyz"], d["rgb"])
        T_gt = G.make_T(d["axes"].reshape(3, 3).T, d["seg_center"])
        T_pr = G.make_T(h["R"], h["pos"])
        gt = T_gt[:3, 3]
        pe, re = np.linalg.norm(h["pos"] - gt) * 100, rot_deg(h["R"], T_gt[:3, :3])
        print(f"{exp}/{setting}/{seed}: pos {pe:.2f} cm rot {re:.1f} deg, seg pts {len(h['seg_xyz'])}, crop pts {len(h['pos_xyz'])}")

        # 1. SegNet saliency, whole scene (top view)
        ax = axs[r, 0]
        ax.scatter(h["bg_xyz"][:, 0], h["bg_xyz"][:, 1], s=1.5, color="#d9d9d9", linewidths=0, zorder=1)
        sc = heat_scatter(ax, h["seg_xyz"], h["seg_w"] / h["seg_w"].max(), 0, 1, s=5)
        rings(ax, h["ref"], 0, 1, [h["crop_r"]], C["ink2"], ":", label="ManiNet crop")
        ax.plot(*gt[:2], "x", color=GT_COL, ms=9, mew=2.2, zorder=8, label="GT position")
        lo, hi = h["bg_xyz"].min(0), h["bg_xyz"].max(0)
        half = max(hi[0] - lo[0], hi[1] - lo[1]) / 2 + 0.02
        frame(ax, (lo + hi) / 2, 0, 1, half, "x (m)", "y (m)")
        ax.set_title(f"{verdict}: {NAME[exp]} · {SET_LABEL[setting]} · {seed}\n1. SegNet saliency (top view)",
                     loc="left", fontsize=9.5)
        if r == 0:
            ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9, frameon=True)

        # 2./3. ManiNet position heatmap vs GT, top and side view
        wn = h["pos_w"] / h["pos_w"].max()
        for col, (i, j, view, xl, yl) in enumerate(((0, 1, "top view", "x (m)", "y (m)"),
                                                     (0, 2, "side view", "x (m)", "z (m)")), start=1):
            ax = axs[r, col]
            ax.scatter(h["pos_xyz"][:, i], h["pos_xyz"][:, j], s=3, color="#d9d9d9", linewidths=0, zorder=1)
            sc = heat_scatter(ax, h["pos_xyz"], wn, i, j, s=9)
            rings(ax, gt, i, j, [SIGMA, 2 * SIGMA], GT_COL, "--", label="GT heatmap 1σ / 2σ")
            ax.plot(gt[i], gt[j], "x", color=GT_COL, ms=9, mew=2.2, zorder=8, label="GT position")
            ax.plot(h["pos"][i], h["pos"][j], "+", color=PRED_COL, ms=12, mew=1.8, zorder=8, label="Predicted position")
            frame(ax, gt, i, j, 0.08, xl, yl)
            ax.set_title(f"{col + 1}. ManiNet position heatmap vs GT ({view})\npos err {pe:.2f} cm",
                         loc="left", fontsize=9.5)
            if r == 0 and col == 1:
                ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9, frameon=True)
        cb = fig.colorbar(sc, ax=axs[r, 2], fraction=0.046, pad=0.03)
        cb.set_label("predicted weight / max (log)", fontsize=8)
        cb.ax.tick_params(labelsize=7)

        # 4. orientation features: agreement with the GT x axis
        ax = axs[r, 3]
        cos = (h["ori_x"] / (np.linalg.norm(h["ori_x"], axis=1, keepdims=True) + 1e-9)) @ T_gt[:3, 0]
        m = np.abs(h["ori_xyz"][:, 2] - gt[2]) < 0.06
        so = ax.scatter(h["ori_xyz"][m, 0], h["ori_xyz"][m, 1], c=cos[m], cmap="RdBu", vmin=-1, vmax=1, s=9,
                        linewidths=0, zorder=3)
        rings(ax, h["pos"], 0, 1, [h["feat_r"]], PRED_COL, "--", label="pooling radius")
        arrows(ax, T_gt, 0, 1, "-")
        arrows(ax, T_pr, 0, 1, "--")
        frame(ax, gt, 0, 1, 0.08, "x (m)", "y (m)")
        ax.set_title(f"4. Orientation feature vs GT x axis (top view, ±6 cm in z)\nrot err {re:.1f}°",
                     loc="left", fontsize=9.5)
        cb = fig.colorbar(so, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("cos(feature x, GT x)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        if r == 0:
            ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9, frameon=True)
    fig.text(0.01, -0.005, "Grey = points with weight < 0.1% of the maximum. GT heatmap = Gaussian (σ 1.5 cm) around the ground-truth "
             "position (visual reference; training uses MSE on the pose). Column 4: blue = feature x axis agrees with "
             "GT, red = opposite; arrows solid = GT, dashed = prediction (x red, y green).", fontsize=8.5,
             color=C["ink2"], wrap=True)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    path = os.path.join(args.out, "fig5_heatmap_overlay.png")
    fig.savefig(path)
    print("saved", path)


if __name__ == "__main__":
    main()
