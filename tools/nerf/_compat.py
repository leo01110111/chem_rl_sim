"""Small fixes so the 2020 bmild/nerf code runs on current libraries."""
import imageio

_imread = imageio.imread


def _imread_compat(uri, *a, **kw):
    kw.pop("ignoregamma", None)  # removed in imageio >= 2.16 (Pillow plugin)
    return _imread(uri, *a, **kw)


imageio.imread = _imread_compat


# run_nerf saves checkpoints with np.save(path, model.get_weights()): a list of
# differently shaped arrays. NumPy >= 1.24 refuses to build that implicitly, so
# save it as an object array (what old NumPy did); loading already uses
# allow_pickle=True.
import numpy as np

_save = np.save


def _save_compat(file, arr, *a, **kw):
    if isinstance(arr, list) and len({np.shape(x) for x in arr}) > 1:
        obj = np.empty(len(arr), dtype=object)
        obj[:] = arr
        arr = obj
    return _save(file, arr, *a, **kw)


np.save = _save_compat
