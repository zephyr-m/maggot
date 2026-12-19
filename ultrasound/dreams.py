"""УЗИ снов (ZEP-68, питч «первые месяцы», шаг 5): что проигрывает подсознание ночью, картинками.

Ночью (heads/replay.py) подсознание проигрывает слоты быстрой памяти дня вперемешку со снами
эталона об утробе (Parent.dream). Ключ слота и сна — два кадра подряд в пикселях (16×16 каждый),
поэтому их можно просто посмотреть: первый кадр ключа — картинка сна.

Сон — не шум, а то, что эталон думает о мире (Stickgold 2005; Hoel 2021, переобученный мозг):
  * realism_auc — сон ближе к настоящим кадрам утробы, чем «перемешанный сон» (контроль: каждая
    ось образа утробы перемешана между снами — те же величины, связи между осями разорваны).
    Близость — косинус до ближайшего настоящего кадра. AUC > 0,5 — в снах код эталона.
Срез только читает; картинки — matplotlib (лист снов и дня), ночь не меняется.
"""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from heads.replay import dream_keys
from milestones.metrics import auc

SIZE = 16


def pictures(keys):
    """Первый кадр каждого ключа (n, 16, 16): то, что видно во сне."""
    return np.asarray(keys)[:, : SIZE * SIZE].reshape(-1, SIZE, SIZE)


def closeness(images, real):
    """Косинус каждого снимка до ближайшего настоящего кадра."""
    a = images.reshape(len(images), -1)
    b = np.asarray(real, float).reshape(len(real), -1)
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return (a @ b.T).max(1)


def scan(parent, real, rng, n=256):
    """Срез снов: realism_auc и картинки снов и перемешанных снов."""
    dreams = pictures(dream_keys(parent, n, rng))
    control = pictures(dream_keys(parent, n, rng, shuffle=True))
    c = np.r_[closeness(dreams, real), closeness(control, real)]
    y = np.r_[np.ones(len(dreams)), np.zeros(len(control))]
    return {"realism_auc": auc(c, y)}, {"сны утробы": dreams, "перемешанные сны": control}


def sheet(path, rows, cols=8):
    """Лист картинок: rows — {подпись: (n, 16, 16)}, по cols картинок в ряд."""
    fig, axes = plt.subplots(len(rows), cols, figsize=(cols, 1.2 * len(rows)), squeeze=False)
    for ax_row, (title, imgs) in zip(axes, rows.items(), strict=True):
        for j, ax in enumerate(ax_row):
            ax.imshow(imgs[j], cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
        ax_row[0].set_ylabel(title, rotation=0, ha="right", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
