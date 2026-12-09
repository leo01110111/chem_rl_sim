"""Map bmild/nerf scene coordinates back to metres.

run_nerf's LLFF loader rescales the scene by 1/(0.75 * min near bound) and
recentres it on the average camera pose, so NeRF-space units are arbitrary.
poses_bounds.npy written by realsense_to_llff.py is in metres, so the map
back is the similarity transform between the two sets of camera centres.

    from tools.nerf.metric import nerf_to_metric
    M, s = nerf_to_metric("data/nerf/full_scale")   # x_m = M @ [x_nerf, 1]
    print(s, "metres per NeRF unit")

Run as a script to print the transform and its residual.
"""
import os
import sys

import numpy as np

NERF_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "nerf"))


def umeyama(src, dst):
    """Similarity (s, R, t) minimising |dst - (s R src + t)|."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (xs ** 2).sum() * len(src)
    return s, R, mu_d - s * R @ mu_s


def nerf_to_metric(datadir, factor=8, spherify=False):
    sys.path.insert(0, NERF_DIR)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _compat  # noqa: F401
    from load_llff import load_llff_data

    metric = np.load(os.path.join(datadir, "poses_bounds.npy"))[:, :15].reshape(-1, 3, 5)
    _, poses, _, _, _ = load_llff_data(datadir, factor, recenter=True, bd_factor=.75,
                                       spherify=spherify)
    s, R, t = umeyama(poses[:, :3, 3], metric[:, :3, 3])
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = s * R, t
    resid = np.linalg.norm(metric[:, :3, 3] - (poses[:, :3, 3] @ (s * R).T + t), axis=1)
    return M, s, resid


if __name__ == "__main__":
    M, s, resid = nerf_to_metric(sys.argv[1], factor=int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    np.set_printoptions(precision=5, suppress=True)
    print("x_metric = M @ x_nerf, M =\n", M)
    print(f"{s:.5f} m per NeRF unit; camera-centre residual max {resid.max() * 1e3:.3f} mm")
