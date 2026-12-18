"""Готовые видео для утробы и вех: IntPhys 2019 и Physion, сжатые до вида «через живот».

  * IntPhys 2019 (https://intphys.cognitive-ml.fr, CC BY 4.0): dev-часть с разметкой
    «возможно / невозможно», блоки O1–O3, четвёрки роликов (2 возможных, 2 невозможных).
    Разметка теста закрыта (сервер соревнования), поэтому 1.3 считается на dev.
  * Physion (Bear et al. 2021, https://github.com/cogtoolslab/physics-benchmarking-neurips2021):
    обучающие mp4 (PhysionTrain-Dynamics) — ещё один источник приглушённой физики.

Кадр → серый → вычитание фона (медиана по ролику: неподвижное гаснет, как при
привыкании) → площадное сжатие до 16×16 → размытие → шум. Яркость нормируется так,
чтобы самый яркий предмет ролика был около 1, как пятна в утробе.
"""
import glob
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter

from worlds import render16


def _gray(img):
    img = np.asarray(img, np.float32)
    if img.ndim == 3:
        img = img[..., :3].mean(-1)
    return img / (255.0 if img.max() > 1.5 else 1.0)


def _area16(img):
    h, w = img.shape
    s = render16.SIZE
    hh, ww = h - h % s, w - w % s
    img = img[(h - hh) // 2:(h - hh) // 2 + hh, (w - ww) // 2:(w - ww) // 2 + ww]
    return img.reshape(s, hh // s, s, ww // s).mean((1, 3))


def to_womb(frames, rng, stride=1, noise=0.02, blur=0.5):
    """Ролик [T, H, W(, C)] → клип [T', 16, 16] float32 в стиле утробы."""
    g = np.stack([_gray(f) for f in frames[::stride]])
    fg = np.abs(g - np.median(g, axis=0))
    small = np.stack([gaussian_filter(_area16(f), blur) for f in fg])
    small /= max(float(np.percentile(small.max((1, 2)), 90)), 1e-6)
    return np.stack([render16.finish(f.astype(np.float64), noise, rng) for f in small])


# ---------- IntPhys 2019 ----------
def _find_key(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find_key(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_key(v, key)
            if r is not None:
                return r
    return None


def intphys_movies(root, block):
    """Ролики dev-блока: [(сцена, номер ролика, путь)]. root — папка с O1/O2/O3."""
    out = []
    for movie in sorted(glob.glob(os.path.join(root, block, "*", "*"))):
        if os.path.isdir(movie):
            out.append((os.path.basename(os.path.dirname(movie)), os.path.basename(movie), movie))
    return out


def intphys_load(movie_dir, rng, stride=4):
    """Кадры ролика (папка scene/*.png) и метка возможности из status.json."""
    from PIL import Image
    pngs = sorted(glob.glob(os.path.join(movie_dir, "scene", "*.png")))
    frames = [np.asarray(Image.open(p)) for p in pngs]
    possible = None
    sj = os.path.join(movie_dir, "status.json")
    if os.path.exists(sj):
        with open(sj) as f:
            possible = _find_key(json.load(f), "is_possible")
    return to_womb(frames, rng, stride=stride), possible


# ---------- Physion ----------
def mp4_frames(path, max_frames=None):
    import cv2
    cap, out = cv2.VideoCapture(path), []
    while max_frames is None or len(out) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f[..., ::-1])
    cap.release()
    return out


def physion_clips(root, n, rng, length=16, stride=3):
    """n клипов по length кадров из случайных mp4 Physion под root."""
    paths = sorted(glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True))
    if not paths:
        return []
    clips = []
    for p in rng.permutation(paths)[: 2 * n]:
        fr = mp4_frames(p, max_frames=length * stride * 2)
        if len(fr) >= length * stride:
            clips.append(to_womb(fr, rng, stride=stride)[:length])
        if len(clips) >= n:
            break
    return clips
