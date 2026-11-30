"""Evaluate a trained RiEMann model on the Isaac Sim evaluation seeds (plan 11.3).

    python scripts/testing/eval_place.py -exp_name mug -pick_or_place place
    python scripts/testing/eval_place.py -exp_name mug_sim -pick_or_place pick -settings training newpose

Reads data/{exp}/{task}/eval/{setting}/seed_*.npz (world frame, ground truth seg_center/axes), predicts
with the trained SegNet + ManiNet and reports per setting:
  pos_err (m), rot_err (deg), double geodesic sqrt(pos^2 + rot_rad^2) as in the paper (Table 2).
For place files with grasp_in_ee (G), the EE target T_peg_pred @ inv(G) is also compared with the
ground-truth EE target (label A). Predictions are written to
experiments/{exp}/{task}/eval_predictions.npz for the Isaac closed-loop test
(scripts/data_gen/closed_loop_place.py).

Inference is stochastic (downsample_table keeps a random subset of table points). With -repeats N every
scene is evaluated N times (torch seed = -seed + run index); the first run still goes to
eval_predictions.npz and all runs to eval_predictions_repeats.npz (poses [N, scenes, 4, 4]).
"""
import sys
sys.path.append(".")
sys.path.append("scripts/testing")
import argparse
import glob
import os

import numpy as np
import torch

from infer import load_policies, predict

SETTINGS = ["training", "newpose", "instance", "distracting", "all"]


def rot_err(R1, R2):
    return float(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))


def to_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def evaluate(cfgs, root, settings):
    """One pass over all eval files. Returns ({setting: [per-scene error dicts]}, {key: predicted 4x4})."""
    errs_by_setting, preds = {}, {}
    for setting in settings:
        files = sorted(glob.glob(os.path.join(root, setting, "seed_*.npz")))
        if not files:
            print(f"[{setting}] no files under {root}/{setting}")
            continue
        errs = []
        for f in files:
            d = np.load(f)
            pos, R = predict(*cfgs, d["xyz"], d["rgb"], draw_pcd=False, save_ori_feature=False)
            R_gt = d["axes"].reshape(3, 3).T
            e = dict(pos=float(np.linalg.norm(pos - d["seg_center"])), rot=rot_err(R, R_gt))
            e["geo"] = float(np.sqrt(e["pos"] ** 2 + e["rot"] ** 2))
            if "grasp_in_ee" in d.files:
                T_ee = to_T(R, pos) @ np.linalg.inv(d["grasp_in_ee"])
                R_ee_gt = d["ee_target_axes"].reshape(3, 3).T
                e["ee_pos"] = float(np.linalg.norm(T_ee[:3, 3] - d["ee_target_pos"]))
                e["ee_rot"] = rot_err(T_ee[:3, :3], R_ee_gt)
            errs.append(e)
            preds[f"{setting}/{os.path.basename(f)}"] = to_T(R, pos)
        errs_by_setting[setting] = errs
    return errs_by_setting, preds


def fmt(mean):
    msg = (f"pos {mean['pos']*100:.2f} cm  rot {np.rad2deg(mean['rot']):.1f} deg  double-geodesic {mean['geo']:.4f}")
    if "ee_pos" in mean:
        msg += f"  | EE target pos {mean['ee_pos']*100:.2f} cm rot {np.rad2deg(mean['ee_rot']):.1f} deg"
    return msg


def main(args):
    cfgs = load_policies(args.exp_name, args.pick_or_place)
    root = os.path.join("data", args.exp_name, args.pick_or_place, "eval")
    out_dir = os.path.join("experiments", args.exp_name, args.pick_or_place)
    os.makedirs(out_dir, exist_ok=True)
    runs = []
    for k in range(args.repeats):
        if args.repeats > 1:
            # downsample_table keeps a random subset of table points: seed each run so it is reproducible
            torch.manual_seed(args.seed + k)
            print(f"===== run {k + 1}/{args.repeats} (torch seed {args.seed + k})")
        errs, preds = evaluate(cfgs, root, args.settings)
        for setting, e in errs.items():
            mean = {key: float(np.mean([x[key] for x in e])) for key in e[0]}
            print(f"[{setting}] n={len(e)}  " + fmt(mean))
        runs.append((errs, preds))
    out = os.path.join(out_dir, "eval_predictions.npz")          # first run, read by closed_loop_place.py
    np.savez(out, keys=np.array(list(runs[0][1])), poses=np.array(list(runs[0][1].values())))
    print("predictions saved to", out)
    if args.repeats > 1:
        keys = list(runs[0][1])
        rep = os.path.join(out_dir, "eval_predictions_repeats.npz")
        np.savez(rep, keys=np.array(keys), seeds=np.arange(args.seed, args.seed + args.repeats),
                 poses=np.array([[preds[k] for k in keys] for _, preds in runs]))       # [repeats, scenes, 4, 4]
        print("all runs saved to", rep)
        print(f"===== mean ± std over {args.repeats} runs of the per-setting mean")
        for setting in runs[0][0]:
            per_run = [{key: np.mean([x[key] for x in errs[setting]]) for key in errs[setting][0]} for errs, _ in runs]
            pos = np.array([r["pos"] for r in per_run]) * 100
            rot = np.rad2deg([r["rot"] for r in per_run])
            print(f"[{setting}] pos {pos.mean():.2f} ± {pos.std():.2f} cm  rot {rot.mean():.1f} ± {rot.std():.1f} deg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-exp_name", type=str, default="mug")
    parser.add_argument("-pick_or_place", type=str, choices=["pick", "place"], default="place")
    parser.add_argument("-settings", nargs="*", default=SETTINGS)
    parser.add_argument("-repeats", type=int, default=1, help="evaluate every scene this many times (seeded)")
    parser.add_argument("-seed", type=int, default=0, help="torch seed of the first repeat")
    main(parser.parse_args())
