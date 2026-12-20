"""Сон посреди разговора (ZEP-134, Zephyr 20.12: «сам решает, когда спать», «и посреди разговора»).

Давление сна — процесс S Борбели в подсознании (heads.subconscious.Sleep). Наяву каждый такт
микрофона копит его: часы его дня — доля сессии (сессия — его день бодрствования, как в журнале
жизни) × часов без сна в его возрасте; нагрузка — что нового: удивление и любопытство пульса
(runs/live/pulse.py, SEEKING), услышанные слова; скука (влечение ≈ 1) нагрузки не даёт. Дошло до
порога и не плачет по маме — засыпает: подсознание учит образ дня и снит его, связка слов
проигрывает пары (как ночью, life.night), сны идут в окно Rerun вместо глаз, в окне MuJoCo темно;
поспал — давление у нижнего порога, проснулся, разговор идёт дальше.
"""

import time

import numpy as np

from heads.subconscious import CALL, awake_hours

DAY_MONTH = 30.4  # дней в месяце: возраст в месяцах из дней жизни
DREAMS = 12  # снов в окно за один сон
DREAM_SHOW = 0.25  # с на один сон в окне: чтобы мама успела увидеть
NAP_REPLAY = 4  # шагов проигрывания слов во сне днём (ночью — NIGHT_STEPS)


def months(life):
    """Сколько ему месяцев после рождения: прожитые дни жизни (сессии от 5 мин, Life.age)."""
    return life.age / DAY_MONTH


def load(now, heard):
    """Нагрузка такта ∈ [0, 1]: новое (1 − скука), удивление сверх обычного, услышал ли слово."""
    signals = [float(heard)]
    if now and "boredom" in now:
        signals += [1.0 - now["boredom"], float(np.clip(now["surprise"] - 1.0, 0.0, 1.0))]
    return float(np.mean(signals))


def tire(life, sleep, dt, day_seconds, now, heard):
    """Такт бодрствования dt с: давление растёт. Возвращает нагрузку такта."""
    k = load(now, heard)
    sleep.step(dt / day_seconds * awake_hours(months(life)), k, months(life))
    return k


def doze(life, view, rng, game=None, pause=time.sleep):
    """Уснул: дневной сон с короткой учёбой, сны — в окно, давление сброшено; проснулся."""
    sleep = life.parts["subconscious/sleep"]
    sleep.asleep = True
    view.said("😴 уснул")
    if game is not None:
        game.sleep(True)
    with life.lock:
        life.night(NAP_REPLAY, log=False)
    dreamer = life.parts.get("subconscious/dreamer")
    if dreamer is not None and dreamer.Z is not None:
        for eyes in dreamer.dream(DREAMS, rng):
            view.dream(eyes)
            pause(DREAM_SHOW)
    sleep.nap()
    sleep.asleep = False
    if game is not None:
        game.sleep(False)
    life.save()
    view.said("🌅 проснулся")


def sleepy(life, longing):
    """Пора спать: давление у порога, а не плачет по маме (тоска не у порога зова)."""
    sleep = life.parts.get("subconscious/sleep")
    return sleep is not None and sleep.sleepy(calling=longing.level >= CALL)
