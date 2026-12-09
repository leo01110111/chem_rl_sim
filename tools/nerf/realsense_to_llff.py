"""Convert a RealSense ROS 2 bag (rs-record .db3) into a metric-scale LLFF
dataset that bmild/nerf can train on.

Pipeline
  1. Pick the sharpest colour frame in every window of --every frames.
  2. Undistort to an ideal pinhole with the principal point at the exact image
     centre (NeRF's get_rays assumes cx = W/2, cy = H/2, fx = fy).
  3. Register the nearest depth frame into each kept colour frame.
  4. COLMAP (pycolmap) SfM with the intrinsics fixed.
  5. Metric scale = median(RealSense depth / COLMAP depth) over every
     triangulated point observation. Poses and bounds are written in metres.
  6. Write images/, images_<f>/, poses_bounds.npy, and metric.json.

Usage
  ~/miniconda3/envs/nerf/bin/python tools/nerf/realsense_to_llff.py \
      realsense_data/full_scale.db3 data/nerf/full_scale --every 15
"""
import argparse
import json
import os
import shutil
import sqlite3

import cv2
import numpy as np
import pycolmap
from rosbags.typesys import Stores, get_typestore

COLOR = "/device_0/sensor_1/Color_0/image"
DEPTH = "/device_0/sensor_0/Depth_0/image"
TS = get_typestore(Stores.ROS2_JAZZY)


class Bag:
    def __init__(self, path):
        self.c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        self.topics = {n: (i, t) for i, n, t, *_ in self.c.execute("select * from topics")}

    def iter(self, name, ids=None):
        i, t = self.topics[name]
        q = "select id, timestamp, data from messages where topic_id=? order by timestamp"
        for mid, stamp, data in self.c.execute(q, (i,)):
            yield mid, stamp, data, t

    def by_id(self, mid):
        (data, tid), = self.c.execute("select data, topic_id from messages where id=?", (mid,))
        t = next(t for (i, t) in self.topics.values() if i == tid)
        return TS.deserialize_cdr(data, t)

    def first(self, name):
        _, _, d, t = next(self.iter(name))
        return TS.deserialize_cdr(d, t)

    def stamps(self, name):
        i, _ = self.topics[name]
        return np.array(self.c.execute(
            "select id, timestamp from messages where topic_id=? order by timestamp", (i,)).fetchall())

    def static_tf(self, child):
        i, t = self.topics["/tf_static"]
        for (d,) in self.c.execute("select data from messages where topic_id=?", (i,)):
            for tr in TS.deserialize_cdr(d, t).transforms:
                if tr.child_frame_id == child:
                    q, p = tr.transform.rotation, tr.transform.translation
                    return quat_to_R(q.w, q.x, q.y, q.z), np.array([p.x, p.y, p.z])
        raise KeyError(child)


def quat_to_R(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def to_img(m):
    if m.encoding == "rgb8":
        return np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)[:, :, ::-1].copy()
    if m.encoding == "mono16":
        return np.frombuffer(m.data, np.uint16).reshape(m.height, m.width).copy()
    raise ValueError(m.encoding)


def register_depth(depth_m, Kd, R_dc, t_dc, Kc, dist_c, newK, hw):
    """Depth image (metres, depth frame) -> sparse depth in undistorted colour frame.
    p_color = R_dc @ p_depth + t_dc."""
    H, W = hw
    v, u = np.nonzero(depth_m > 0)
    z = depth_m[v, u]
    x = (u - Kd[0, 2]) / Kd[0, 0] * z
    y = (v - Kd[1, 2]) / Kd[1, 1] * z
    P = np.stack([x, y, z], 1) @ R_dc.T + t_dc
    P = P[P[:, 2] > 0.05]
    # The undistorted image is an ideal pinhole with newK.
    uv = P[:, :2] / P[:, 2:3] * [newK[0, 0], newK[1, 1]] + [newK[0, 2], newK[1, 2]]
    ui, vi = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    ok = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui, vi, zz = ui[ok], vi[ok], P[ok, 2]
    out = np.full((H, W), np.inf, np.float32)
    np.minimum.at(out, (vi, ui), zz)  # z-buffer
    out[np.isinf(out)] = 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=15, help="keep the sharpest frame per window")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--factor", type=int, default=2, help="also write images_<factor>/")
    ap.add_argument("--min-near", type=float, default=0.15, help="clamp near bound (metres)")
    ap.add_argument("--extrinsic", choices=["direct", "inverse"], default=None,
                    help="how to read the ref_0->Color tf; default tries both and keeps the "
                         "one with the tighter depth-ratio spread")
    args = ap.parse_args()

    bag = Bag(args.bag)
    out = os.path.abspath(args.out)
    img_dir = os.path.join(out, "images")
    os.makedirs(img_dir, exist_ok=True)

    ci = bag.first(COLOR + "/camera_info")
    di = bag.first(DEPTH + "/camera_info")
    Kc, dist_c = np.array(ci.k).reshape(3, 3), np.array(ci.d)
    Kd = np.array(di.k).reshape(3, 3)
    H, W = ci.height, ci.width
    f = float(Kc[0, 0])
    newK = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    map1, map2 = cv2.initUndistortRectifyMap(Kc, dist_c, None, newK, (W, H), cv2.CV_32FC1)
    depth_units = float(bag.first("/device_0/sensor_0/option/Depth_Units/value").data)
    R_rc, t_rc = bag.static_tf("Color")  # depth frame is ref_0 (identity tf)

    # ---- 1. sharpest frame per window
    print("scoring sharpness ...")
    best = {}
    for k, (mid, stamp, d, t) in enumerate(bag.iter(COLOR + "/data")):
        if k < args.start or (args.stop is not None and k >= args.stop):
            continue
        m = TS.deserialize_cdr(d, t)
        g = cv2.cvtColor(cv2.resize(to_img(m), (W // 2, H // 2)), cv2.COLOR_BGR2GRAY)
        s = cv2.Laplacian(g, cv2.CV_64F).var()
        w = (k - args.start) // args.every
        if w not in best or s > best[w][0]:
            best[w] = (s, k, mid, stamp)
    picks = [best[w][1:] for w in sorted(best)]
    print(f"kept {len(picks)} frames")

    # ---- 2/3. undistort colour, register depth
    dstamps = bag.stamps(DEPTH + "/data")
    depth_cache = {}
    names = []
    for k, mid, stamp in picks:
        name = f"frame_{k:05d}.png"
        names.append(name)
        img = cv2.remap(to_img(bag.by_id(mid)), map1, map2, cv2.INTER_LINEAR)
        cv2.imwrite(os.path.join(img_dir, name), img)
        j = np.argmin(np.abs(dstamps[:, 1] - stamp))
        depth_cache[name] = (to_img(bag.by_id(int(dstamps[j, 0]))).astype(np.float32) * depth_units,
                             abs(int(dstamps[j, 1]) - stamp) / 1e6)
    dt = [v[1] for v in depth_cache.values()]
    print(f"colour/depth stamp offset: median {np.median(dt):.1f} ms, max {np.max(dt):.1f} ms")

    if args.factor > 1:
        d2 = os.path.join(out, f"images_{args.factor}")
        os.makedirs(d2, exist_ok=True)
        for n in names:
            im = cv2.imread(os.path.join(img_dir, n))
            cv2.imwrite(os.path.join(d2, n), cv2.resize(
                im, (W // args.factor, H // args.factor), interpolation=cv2.INTER_AREA))

    # ---- 4. COLMAP
    sfm = os.path.join(out, "colmap")
    if os.path.exists(sfm):
        shutil.rmtree(sfm)
    os.makedirs(sfm)
    db = os.path.join(sfm, "database.db")
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = f"{f},{f},{W / 2},{H / 2}"
    pycolmap.extract_features(db, img_dir, camera_mode=pycolmap.CameraMode.SINGLE,
                              reader_options=reader)
    seq = pycolmap.SequentialPairingOptions()
    seq.overlap = 20
    seq.quadratic_overlap = True
    pycolmap.match_sequential(db, pairing_options=seq)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = False
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    recs = pycolmap.incremental_mapping(db, img_dir, sfm, options=opts)
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    print(rec.summary())
    rec.write(sfm)

    # ---- 5. metric scale from depth
    def ratios(R_dc, t_dc):
        r = []
        for im in rec.images.values():
            if not im.has_pose:
                continue
            dm = register_depth(depth_cache[im.name][0], Kd, R_dc, t_dc, Kc, dist_c, newK, (H, W))
            w2c = im.cam_from_world()
            for p2 in im.points2D:
                if not p2.has_point3D():
                    continue
                zc = (w2c * rec.points3D[p2.point3D_id].xyz)[2]
                u, v = int(round(p2.xy[0] - 0.5)), int(round(p2.xy[1] - 0.5))  # COLMAP: pixel centre at +0.5
                if 0 <= u < W and 0 <= v < H and dm[v, u] > 0 and zc > 0:
                    r.append(dm[v, u] / zc)
        r = np.array(r)
        med = np.median(r)
        return med, np.median(np.abs(r - med)) / med, len(r)

    cand = {"direct": (R_rc, t_rc), "inverse": (R_rc.T, -R_rc.T @ t_rc)}
    if args.extrinsic:
        cand = {args.extrinsic: cand[args.extrinsic]}
    res = {k: ratios(*v) for k, v in cand.items()}
    for k, (s, mad, n) in res.items():
        print(f"extrinsic {k}: scale {s:.5f} m/unit, rel. MAD {mad:.3%}, n={n}")
    ext = min(res, key=lambda k: res[k][1])
    s, mad, n = res[ext]

    # ---- 6. LLFF poses_bounds.npy in metres (same convention as LLFF's imgs2poses)
    reg = {im.name: im for im in rec.images.values() if im.has_pose}
    kept = [n_ for n_ in names if n_ in reg]
    for n_ in names:
        if n_ not in reg:  # LLFF needs one pose per image file
            for d in [img_dir] + ([os.path.join(out, f"images_{args.factor}")] if args.factor > 1 else []):
                os.remove(os.path.join(d, n_))
    print(f"{len(kept)}/{len(names)} frames registered")
    pts = {pid: p.xyz * s for pid, p in rec.points3D.items()}
    rows = []
    for n_ in kept:
        im = reg[n_]
        w2c = np.eye(4)
        w2c[:3] = im.cam_from_world().matrix()
        w2c[:3, 3] *= s
        c2w = np.linalg.inv(w2c)
        vis = np.array([pts[p.point3D_id] for p in im.points2D if p.has_point3D()])
        z = (vis - c2w[:3, 3]) @ c2w[:3, 2]
        z = z[z > 0]
        # Robust bounds: the LLFF loader keys its scale and (no_ndc) near plane off the
        # global min, so one stray point near the lens would wreck it.
        close = max(np.percentile(z, 1.0), args.min_near)
        far = np.percentile(z, 99.5) * 1.1
        P = np.concatenate([c2w[:3, :4], np.array([[H], [W], [f]])], 1)
        P = np.concatenate([P[:, 1:2], P[:, 0:1], -P[:, 2:3], P[:, 3:5]], 1)  # -> [down, right, back]
        rows.append(np.concatenate([P.ravel(), [close, far]]))
    np.save(os.path.join(out, "poses_bounds.npy"), np.array(rows))

    meta = dict(
        units="metres",
        colmap_to_metric=float(s), scale_rel_mad=float(mad), scale_samples=int(n),
        extrinsic_convention=ext,
        intrinsics=dict(fx=f, fy=f, cx=W / 2, cy=H / 2, width=W, height=H),
        frames=kept, bag=os.path.abspath(args.bag), every=args.every,
        note="poses_bounds.npy is in metres in the COLMAP world frame (scaled). "
             "run_nerf's LLFF loader rescales and recenters internally; use "
             "tools/nerf/metric.py to map NeRF coordinates back to metres.")
    with open(os.path.join(out, "metric.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"wrote {out}  (scale {s:.5f}, ±{mad:.2%})")


if __name__ == "__main__":
    main()
