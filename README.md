<h2 align="center">
  <b>RiEMann: Near Real-Time SE(3)-Equivariant Robot Manipulation without Point Cloud Segmentation</b>

<div align="center">
    <a href="https://arxiv.org/abs/2403.19460" target="_blank">
    <img src="https://img.shields.io/badge/Paper-arXiv-green" alt="Paper ArXiv"></a>
    <a href="https://riemann-web.github.io/" target="_blank">
    <img src="https://img.shields.io/badge/Page-RiEMann-blue" alt="Project Page"/></a>
</div>
</h2>

This is the official code repository of **RiEMann: Near Real-Time SE(3)-Equivariant Robot Manipulation without Point Cloud Segmentation**.

<!-- For more information, please visit our [**project page**](). -->

## Overview

RiEMann is an SE(3)-equivariant robot manipulation algorithm that can generalize to novel SE(3) object poses with only 5 to 10 demonstrations.

![image](imgs/web_teaser.gif)


## Installation

### Using pixi (training, linux-64)

The environment is locked in `pixi.toml` / `pixi.lock`. It contains Python 3.8, PyTorch 2.0.1 with CUDA 11.8, the PyG extensions and DGL 1.1.2, all installed from conda channels. `pixi install` checks that the NVIDIA driver supports CUDA 11.8 (driver >= 520).

Choose the environment for your GPU type with `-e <gpu>`, and pass the same `-e` to every `pixi run`:

```bash
pixi install -e rtx5090                   # once; replace rtx5090 with your GPU type
pixi run -e rtx5090 check                 # versions, visible GPUs and the GPU-type settings
pixi run -e rtx5090 train-seg mug pick    # step 1: SE3SegNet
pixi run -e rtx5090 train-mani mug pick   # step 2: SE3ManiNet
# or: pixi run -e rtx5090 train mug pick
```

All environments contain the same packages. They differ only in two environment variables:

| Environment | Intended GPU | `PYTORCH_JIT=0` | `RIEMANN_GRAD_CHECKPOINT=1` |
|---|---|---|---|
| `default` | sm_90 or older with 80 GB of memory | no | no |
| `rtx4090` | sm_90 or older with 24–48 GB of memory | no | yes |
| `rtx5090` | Blackwell (sm_100 / sm_120) | yes | yes |

- **`PYTORCH_JIT=0`** is needed on GPUs newer than sm_90. PyTorch 2.0.1+cu118 has no kernels for them and runs through the driver's PTX JIT. Its TorchScript fuser, however, fails with `nvrtc: error: invalid value for --gpu-architecture`. No DGL release supports Blackwell natively, so a newer PyTorch is not an option.
- **`RIEMANN_GRAD_CHECKPOINT=1`** recomputes each equivariant convolution during the backward pass. Training becomes about 20% slower. The parameters do not change, so the checkpoints are the same as without it. A `"grad_checkpoint"` key in a config's `seg` / `mani` section overrides the variable.
- Outside pixi (the manual installation below), set the same variables yourself.

#### Which GPUs can train RiEMann

Training memory grows with the number of radius-graph edges: at `radius_threshold` 0.1, SegNet builds about 0.4–0.54 M edges per sample. The measurements below come from `mug/pick` with the shipped configs.
- **With gradient checkpointing**, the peak was 20.5 GB for SegNet and 19.5 GB for ManiNet. The worst sample needs about 22 GiB.
- **Without it**, SegNet runs out of memory on 32 GB. The exact peak has not been measured.

| GPU (examples) | Architecture | Memory | Can train? | Environment | Tested |
|---|---|---|---|---|---|
| RTX 3080 / 4080, other cards < 24 GB | sm_86 / sm_89 | ≤ 16 GB | No: the worst sample needs ~22 GiB even with checkpointing | — | — |
| RTX 3090, RTX 4090, A5000 | sm_86 / sm_89 | 24 GB | Yes, with little memory to spare | `rtx4090` | No |
| A100 40 GB, A6000, L40S | sm_80 / sm_86 / sm_89 | 40–48 GB | Yes | `rtx4090` | No |
| A100 80 GB, H100 | sm_80 / sm_90 | 80 GB | Probably without checkpointing. If it runs out of memory, use `rtx4090` | `default` | No |
| RTX 5090 | sm_120 | 32 GB | Yes (~105 s per SegNet epoch, ~55 s per ManiNet epoch) | `rtx5090` | **Yes** |
| RTX PRO 6000 Blackwell, B200 | sm_120 / sm_100 | 96 GB+ | Yes | `rtx5090` | No |
| DGX Spark (GB10) | sm_121, aarch64 | 128 GB unified | Not with pixi (linux-64 only). The manual installation can run inference | — | — |

Blackwell GPUs also need a driver that supports them (R570 or newer).

### Manual installation (conda + pip)

### 1. Create virtual environment
```bash
conda create -n equi python==3.8
conda activate equi
```

Not sure if other python versions are OK.

### 2. Installation

1. Install [PyTorch](https://pytorch.org/). RiEMann is tested on CUDA version 11.7 and PyTorch version 2.0.1. Not sure if other versions are OK.

2. Install [torch-sparse](https://github.com/rusty1s/pytorch_sparse), [torch-scatter](https://github.com/rusty1s/pytorch_scatter), [torch-cluster](https://github.com/rusty1s/pytorch_cluster), and [dgl](https://www.dgl.ai/pages/start.html) according to their official installation guidance. We recommend to use the following commands to install:
```
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.1+${CUDA}.html
pip install torch-cluster -f https://data.pyg.org/whl/torch-2.0.1+${CUDA}.html
pip install dgl -f https://data.dgl.ai/wheels/cu117/repo.html
pip install dglgo -f https://data.dgl.ai/wheels-test/repo.html
```

3. ```pip install -r requirements.txt```

## Data Preparation

Please put your data in the `data/{your_exp_name}`. We provide the demonstrations for the mug-pick experiment at `data/mug/pick`, both for training and testing.

The demonstration file is a .npz file and is in the following data structure:
```
{
  "xyz": np.array([traj_num, video_len, point_num, 3]),
  "rgb": np.array([traj_num, video_len, point_num, 3]),
  "seg_center": np.array([traj_num, video_len, 3]), 
  "axes": np.array([traj_num, video_len, 9])
}
```
where the *seg_center* is the target position, and *axes* the target rotation, representated in the unit orthonormal basis of 3 axes v1, v2, v3 of the rotation matrix: [v1x, v1y, v1z, v2x, v2y, v2z, v3x, v3y, v3z].

## Training

As stated in our paper, there is an SE(3)-invariant network $\phi$ that extracts the saliency map, and an SE(3)-equivariant network $\psi$ that leverages the saliency map to predict the target pose. **We must first train $\phi$, then train $\psi$.**

1. `python scripts/training/train_seg.py`

2. `python scripts/training/train_mani.py`

After these training, you will get a `seg_net.pth` and a `mani_net.pth` under `experiments/{your_exp_name}`.

Different hyperparameters in the config file leads to different performance, training speed, and memory cost. Have a try!

## Pretrained Weights

Trained checkpoints for mug pick / place and plane pick / place are on Hugging Face: [kodaiyen/RiEMann](https://huggingface.co/kodaiyen/RiEMann). The files use the same layout as this repository, so they can be downloaded straight into the repo root:

```bash
pip install -U huggingface_hub    # or, without changing the env: pixi exec --spec huggingface_hub hf ...
hf download kodaiyen/RiEMann --include "experiments/*" --local-dir .
```

This places `segnet.pth` and `maninet.pth` under `experiments/{mug,plane}/{pick,place}/`, which is where `infer.py` and `eval_place.py` look for them. The matching configs are already in `config/`. To fetch only one task, narrow the pattern, for example `--include "experiments/mug/place/*"`.

| Task | Training data |
|---|---|
| `mug/pick` | Real, 10 demos (`data/mug/pick`) |
| `mug/place` | Isaac Sim, 10 demos (`data/mug/place`) |
| `plane/pick` | Real, 10 demos (`data/plane/pick`) |
| `plane/place` | Isaac Sim, 10 demos (`data/plane/place`) |

See the [model card](https://huggingface.co/kodaiyen/RiEMann) for the place-task evaluation results and known limitations.

## Evaluation

Run `python scripts/testing/infer.py`. You can select the testing demonstrations in the input arguments. After this you will get a `pred_pose.npz` that records the predicted target pose.

We provide different scripts for result and feature visualization in `scripts/testing`.

## Citing
```
@inproceedings{gao2024riemann,
   title={RiEMann: Near Real-Time SE(3)-Equivariant Robot Manipulation without Point Cloud Segmentation},
   author={Gao, Chongkai and Xue, Zhengrong and Deng, Shuying and Liang, Tianhai and Yang, Siqi and Zhu, Yuke},
   booktitle={arXiv preprint arXiv:2403.19460},
   year={2024}
}
```