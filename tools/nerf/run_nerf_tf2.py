"""Run the unmodified bmild/nerf (TF 1.15 code) under TensorFlow 2.x.

The only TF1-only API the original run_nerf.py uses is tf.contrib.summary
(TensorBoard logging). This shim maps it onto tf.summary and then executes
third_party/nerf/run_nerf.py as __main__, so the submodule stays pristine.

Usage (from anywhere):
    ~/miniconda3/envs/nerf/bin/python tools/nerf/run_nerf_tf2.py --config <cfg.txt>
"""
import contextlib
import os
import runpy
import sys
import types

# run_nerf_helpers uses the Keras 2 API (tf.keras.Input(shape=int), ...); TF >= 2.16
# ships Keras 3, so route tf.keras to the tf-keras package instead.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf

import _compat  # noqa: F401  (imageio fix for load_llff)

NERF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "..", "third_party", "nerf")
NERF_DIR = os.path.normpath(NERF_DIR)

# Don't grab all GPU memory up front; NERF_GPU_MEM_MB caps it on shared GPUs.
_cap = os.environ.get("NERF_GPU_MEM_MB")
for gpu in tf.config.list_physical_devices("GPU"):
    if _cap:
        tf.config.set_logical_device_configuration(
            gpu, [tf.config.LogicalDeviceConfiguration(memory_limit=int(_cap))])
    else:
        tf.config.experimental.set_memory_growth(gpu, True)


def _step():
    return tf.compat.v1.train.get_or_create_global_step()


@contextlib.contextmanager
def _every_n(n):
    with tf.summary.record_if(lambda: tf.equal(_step() % n, 0)):
        yield


class _Writer:
    def __init__(self, logdir):
        self._w = tf.summary.create_file_writer(logdir)

    def set_as_default(self):
        self._w.set_as_default()


summary = types.SimpleNamespace(
    create_file_writer=_Writer,
    record_summaries_every_n_global_steps=_every_n,
    scalar=lambda name, x: tf.summary.scalar(name, x, step=_step()),
    histogram=lambda name, x: tf.summary.histogram(name, x, step=_step()),
    # tf.summary.image accepts uint8 or float in [0, 1].
    image=lambda name, x: tf.summary.image(name, x, step=_step()),
)
tf.contrib = types.SimpleNamespace(summary=summary)
tf.log = tf.math.log  # removed TF1 alias (used for the PSNR metric)
# run_nerf checkpoints the optimizer with get_weights(), which only the legacy
# (TF 1.x-style) Keras optimizers have.
tf.keras.optimizers.Adam = tf.keras.optimizers.legacy.Adam

# TF 1.x tf.maximum returned the non-NaN argument; TF 2 propagates NaN. run_nerf
# relies on the old behaviour for disp = 1/max(1e-10, depth/acc) on empty rays
# (acc = 0 -> 0/0), and then aborts on check_numerics. Restore it for floats.
_maximum = tf.maximum


def _maximum_tf1(x, y, name=None):
    x, y = tf.convert_to_tensor(x), tf.convert_to_tensor(y)
    if x.dtype.is_floating or y.dtype.is_floating:
        dt = x.dtype if x.dtype.is_floating else y.dtype
        x, y = tf.cast(x, dt), tf.cast(y, dt)
        x = tf.where(tf.math.is_nan(x), tf.constant(-float("inf"), dt), x)
        y = tf.where(tf.math.is_nan(y), tf.constant(-float("inf"), dt), y)
    return _maximum(x, y, name=name)


tf.maximum = _maximum_tf1

if __name__ == "__main__":
    sys.path.insert(0, NERF_DIR)
    sys.argv[0] = os.path.join(NERF_DIR, "run_nerf.py")
    runpy.run_path(sys.argv[0], run_name="__main__")
