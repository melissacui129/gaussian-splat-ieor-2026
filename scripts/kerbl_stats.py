"""
Size and render speed of a trained paper-era 3DGS model, measured like our own evaluate() in
train_factorized.py so the two can be compared on the same GPU:
  - Gaussians = rows of the saved point cloud; trainable parameters = scalars of the six learned tensors
    (xyz 3, SH 48 at degree 3, scaling 3, rotation 4, opacity 1 -> 59 per Gaussian), as in Melissa's baseline
  - render time = median over the test views (first view excluded as warm-up) of one call of the 3DGS
    renderer, CUDA-synchronised before and after, no disk I/O; FPS = 1 / median

Run from the 3DGS checkout (the CUDA extensions on PYTHONPATH), e.g.
    python <repo>/scripts/kerbl_stats.py -m <model dir> [--iteration 7000]
Writes <model dir>/stats.json.
"""
import json
import os
import sys
import time
from argparse import ArgumentParser

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from arguments import ModelParams, PipelineParams, get_combined_args   # noqa: E402
from gaussian_renderer import GaussianModel, render                   # noqa: E402
from scene import Scene                                                # noqa: E402

parser = ArgumentParser()
model_args, pipe_args = ModelParams(parser, sentinel=True), PipelineParams(parser)
parser.add_argument("--iteration", default=-1, type=int)
args = get_combined_args(parser)
dataset, pipe = model_args.extract(args), pipe_args.extract(args)

with torch.no_grad():
    g = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, g, load_iteration=args.iteration, shuffle=False)
    bg = torch.tensor([1.0, 1, 1] if dataset.white_background else [0.0, 0, 0], device="cuda")
    cams = scene.getTestCameras()
    times = []
    for cam in cams:
        torch.cuda.synchronize(); t = time.perf_counter()
        render(cam, g, pipe, bg)["render"]
        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
    t_med = float(np.median(times[1:]))
    n = g.get_xyz.shape[0]
    params = sum(t.numel() for t in (g._xyz, g._features_dc, g._features_rest, g._scaling, g._rotation, g._opacity))
    out = dict(gaussians=n, trainable_parameters=params, params_per_gaussian=params / n,
               model_MiB=params * 4 / 2 ** 20, test_views=len(cams), render_ms_median=t_med * 1000,
               render_fps=1.0 / t_med, width=cams[0].image_width, height=cams[0].image_height,
               gpu=torch.cuda.get_device_name())
    with open(os.path.join(dataset.model_path, "stats.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
