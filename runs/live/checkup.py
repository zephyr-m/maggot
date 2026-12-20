"""УЗИ живого (ZEP-142; питч целостности, диск Г, Г2 — выбор Zephyr «а»): после ночи — зонды вех на копии жизни.

Вехи на свежих сидах остаются официальными (пререгистрация). Здесь — тот же живой Maggot, что говорит с
мамой: его зрение, связка слов, голос и метакогниция, и те же функции вех (milestones/stage2), но без
порогов: в журнал дня идут только числа (как УЗИ — смотрим, не ставим оценку). Жизнь не меняется:
зонды смотрят на копии частей.

Что меряется на живом (Г7 питча): то, что у жизни уже есть как навык —
  * 2.2 слова: выбор сцены по слову из WORDS_CHOICES невиданных сцен 3D-комнаты; контроль — чистая связка;
  * 2.3 зрение: линейный зонд 22 понятий на признаках зрения жизни (учится на половине сцен);
  * 2.8 голос: повтор 22 слов мамы по карте голоса жизни, пробы рядом;
  * 2.9 постоянство: удивление метакогниции жизни на пробах пряток.
Вехи, где навык учится в самой вехе (2.1, 2.4–2.7), на живом не меряются: навыка в жизни нет — так и пишем.
"""

import copy
import logging
import time

import numpy as np

from heads.binding import Words
from milestones import thresholds as T
from milestones.stage2 import m2_2_words as m22
from milestones.stage2 import m2_3_vision as m23
from milestones.stage2 import m2_8_voice as m28
from runs.experiments import permanence, voice
from runs.experiments.stage1 import plain
from worlds.postnatal.mother.words import WORDS
from worlds.room3d import room as room3d

POOL = 4  # невиданных сцен 3D-комнаты на понятие
FRAMES = 6  # кадров на сцену (0,3 с): глаза на предмете
TRIALS = 20  # проб выбора на слово (в вехе 2.2 — WORDS_TRIALS)
SKIP = {  # навык этих вех учится в самой вехе — в жизни его нет
    "2.1": "связка звука и картинки учится в вехе, в жизни её нет",
    "2.4": "связка «что» учится в вехе, в жизни её нет",
    "2.5": "«это сделал я» — мобиль в кроватке, в 3D-комнате его нет",
    "2.6": "ожидание громкости учится в вехе, в жизни его нет",
    "2.7": "дотягивание — руки, в живом режиме рук нет",
}
log = logging.getLogger("maggot")


def gray(eyes):
    """Оба глаза (2, 64, 64, 3) uint8 → кадр 64×64 серым в [0, 1] (как runs.live.gray)."""
    return eyes.astype(np.float32).mean((0, 3)) / 255.0


def pool(seed, see, n=None, **room):
    """{понятие: признаки кадров (n, FRAMES, d)}: n (None — POOL) сцен с одним предметом, глаза на нём."""
    out = {}
    for c in WORDS:
        scenes = []
        for j in range(POOL if n is None else n):
            r = room3d.Room([c], seed=seed * 1000 + 700 + j, **room)
            frames = []
            for _ in range(FRAMES):
                r.step()
                r.look(r.where(c))
                frames.append(gray(r.eyes()))
            r.close()
            scenes.append(see(np.stack(frames)))
        out[c] = np.stack(scenes)
    return out


def words(life, scenes, rng):
    """2.2 на живом: связка слов жизни против чистой связки той же длины."""
    head = life.get("consciousness/words")
    if head is None:
        return {"skip": "связки слов ещё нет: мама ещё не говорила"}
    means = {c: s.mean(1) for c, s in scenes.items()}
    fresh = Words(head.W.shape[0], life.seed)
    res = m22.check(
        m22.trials(head.choose, means, WORDS, rng, n=TRIALS),
        m22.trials(fresh.choose, means, WORDS, rng, n=TRIALS),
    )
    return {"metrics": res.metrics, "acc_pp": res.details["acc_pp"], "chance_pp": 100 / T.WORDS_CHOICES}


def vision(scenes):
    """2.3 на живом: зонд понятий на признаках кадров; учится на первой половине сцен, проверка — на второй."""
    half = POOL // 2
    split = [(s[:half], s[half:]) for s in scenes.values()]
    train = np.concatenate([a.reshape(-1, a.shape[-1]) for a, _ in split])
    test = np.concatenate([b.reshape(-1, b.shape[-1]) for _, b in split])
    y = np.repeat(list(scenes), half * FRAMES)
    y_test = np.repeat(list(scenes), (POOL - half) * FRAMES)
    return {"metrics": {"vision_pp": m23.probe(train, y, test, y_test)}, "chance_pp": 100 / len(scenes)}


def voices(life, rng):
    """2.8 на живом: повторы по копии карты голоса жизни (пробы учат копию, не жизнь)."""
    skill = life.get("consciousness/voice")
    if skill is None or not skill.heard:
        return {"skip": "голоса ещё нет: не лепетал"}
    res = m28.check(*voice.repeats(copy.deepcopy(skill), rng))
    return {"metrics": res.metrics, "hearing_gain": res.details["words"]["hearing_gain"]}


def hidden(life, **room):
    """2.9 на живом: удивление копии метакогниции жизни (не учится) на пробах пряток."""
    model = copy.deepcopy(life.parts["parent"])
    model.learning = False
    return {"metrics": permanence.permanence(life.seed, model, **room).metrics}


def run(life, see, **room):
    """УЗИ живого: {веха: {"metrics": …} | {"skip": почему} | {"error": что сломалось}} + секунды.
    see — зрение жизни (runs.live.life.seeing); room — как у room3d.Room. Сбой зонда — тревога, не падение."""
    t0, rng = time.monotonic(), np.random.default_rng(life.seed * 100 + len(life.days))
    out = {k: {"skip": why} for k, why in SKIP.items()}
    scenes = None
    probes = {
        "2.2": lambda: words(life, scenes, rng),
        "2.3": lambda: vision(scenes),
        "2.8": lambda: voices(life, rng),
        "2.9": lambda: hidden(life, **room),
    }
    for name, probe in probes.items():
        try:
            if scenes is None and name in ("2.2", "2.3"):
                scenes = pool(life.seed, see, **room)
            out[name] = plain(probe())
        except Exception as e:  # один зонд упал, остальные идут; сбой — в тревогу
            log.exception("УЗИ живого, веха %s: %s", name, e)  # с трассировкой: где упало (ZEP-145)
            out[name] = {"error": f"{type(e).__name__}: {e}"}
    out["seconds"] = round(time.monotonic() - t0, 1)
    return dict(sorted(out.items()))
