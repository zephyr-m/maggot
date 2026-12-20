"""УЗИ снов (ZEP-68, питч «первые месяцы», шаг 5): что проигрывает подсознание ночью, картинками.

Ночью (heads/replay.py) подсознание проигрывает слоты быстрой памяти дня вперемешку со снами
эталона об утробе (Parent.dream). Ключ слота и сна — два кадра подряд в пикселях (16×16 каждый),
поэтому их можно просто посмотреть: первый кадр ключа — картинка сна.

Сон — не шум, а то, что эталон думает о мире (Stickgold 2005; Hoel 2021, переобученный мозг):
  * realism_auc — сон ближе к настоящим кадрам утробы, чем «перемешанный сон» (контроль: каждая
    ось образа утробы перемешана между снами — те же величины, связи между осями разорваны).
    Близость — косинус до ближайшего настоящего кадра. AUC > 0,5 — в снах код эталона.
Срез только читает; картинки — matplotlib (лист снов и дня), ночь не меняется.

Сны 3D-комнаты (решение Zephyr 20.12): день — эпизоды в комнате worlds.room3d с настоящими сканами,
глаза следят за первым предметом, подсознание (heads.subconscious.Dreamer) копит стереокадры и ночью
снит из образа дня. realism_auc тот же: сон ближе к пережитому, чем контроль с разорванными осями.
"""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from heads.replay import dream_keys
from heads.subconscious import Dreamer
from milestones.metrics import auc
from worlds.room3d import room as room3d
from worlds.room3d import scans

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


EPISODES = 8  # эпизодов дня в комнате
FRAMES = 60  # кадров в эпизоде (3 с)
THINGS = 3  # предметов в эпизоде
PUSH = (0.4, 0.0, 0.0)  # м/с: каждый второй эпизод первый предмет катится


def room_day(seed, episodes=EPISODES, frames=FRAMES, **room):
    """День в 3D-комнате: Dreamer со стереокадрами дня; предметы — сканы (scans.SCANS)."""
    rng, kid = np.random.default_rng(seed), Dreamer()
    names = sorted(scans.SCANS)
    for e in range(episodes):
        things = list(rng.choice(names, THINGS, replace=False))
        world = room3d.Room(things, seed=seed * 100 + e, **room)
        if e % 2:
            world.push(things[0], PUSH)
        for _ in range(frames):
            world.step()
            world.look(world.where(things[0]))
            kid.see(world.eyes())
        world.close()
    return kid.night()


def pairs(eyes):
    """Стереокадры (n, 2, h, w, 3) → картинки «левый | правый» (n, h, 2w, 3)."""
    return np.concatenate([eyes[:, 0], eyes[:, 1]], axis=2)


def room_scan(kid, rng, n=256):
    """Срез снов комнаты: realism_auc и картинки дня, снов и контроля (оба глаза рядом)."""
    day = np.asarray(kid.day)
    dreams, control = kid.dream(n, rng), kid.dream(n, rng, shuffle=True)
    c = np.r_[closeness(dreams / 255.0, day), closeness(control / 255.0, day)]
    y = np.r_[np.ones(n), np.zeros(n)]
    seen = (day[:: max(1, len(day) // 8)] * 255).astype(np.uint8).reshape(-1, *kid.shape)
    rows = {"день (оба глаза)": pairs(seen), "сны комнаты": pairs(dreams), "контроль": pairs(control)}
    return {"realism_auc": auc(c, y)}, rows


def sheet(path, rows, cols=8, dpi=80):
    """Лист картинок: rows — {подпись: (n, h, w) серым или (n, h, w, 3) цветом}, по cols в ряд."""
    h, w = next(iter(rows.values())).shape[1:3]
    fig, axes = plt.subplots(len(rows), cols, figsize=(cols * w / h, 1.2 * len(rows)), squeeze=False)
    for ax_row, (title, imgs) in zip(axes, rows.items(), strict=True):
        for j, ax in enumerate(ax_row):
            ax.imshow(imgs[j], cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
        ax_row[0].set_ylabel(title, rotation=0, ha="right", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
