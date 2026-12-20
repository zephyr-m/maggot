"""Мир живого режима в своём потоке (ZEP-146, выбор Zephyr 20.12 «а) мир не ждёт»).

Раньше каждый блок микрофона (0,1 с) сам рисовал оба глаза, двигал физику и вёл три головы. На ПК, где
это дольше 0,1 с, очередь микрофона росла («отстаю на 2–5 с»), и слова приходили поздно. Теперь — как
игровой цикл с фиксированным шагом (Fiedler, «Fix Your Timestep!»; рендер в играх отвязан от ввода):
микрофон только сообщает время сессии и сразу берёт следующий блок, а мир в своём потоке берёт самое
свежее время и догоняет его. Физика догоняет всё время целиком (Room3D.show шагает до t), пропускаются
только лишние кадры глаз: не успел — увидит последний. Пропуски считаются и пишутся в тревогу.
"""

import functools
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

log = logging.getLogger("maggot")
EYES = ThreadPoolExecutor(
    1, thread_name_prefix="eyes"
)  # контекст GL (EGL) живёт в одном потоке: глаза — в нём
WARN_SHARE = 0.5  # доля пропущенных тактов, с которой мир «не успевает» (тревога один раз)


def eyes(fn):
    """Всё, что рисует глаза 3D-комнаты, — в одном потоке «eyes» (контекст GL нельзя делить между потоками):
    вызов из другого потока ждёт его там. Из самого потока — сразу."""

    @functools.wraps(fn)
    def run(*a, **k):
        if threading.current_thread().name.startswith("eyes"):
            return fn(*a, **k)
        return EYES.submit(fn, *a, **k).result()

    return run


class World:
    """Поток мира: at(t) — не ждёт; тик мира — tick(t) с самым свежим t. Контекстный менеджер: выход ждёт
    последний такт (день и ночь — после него)."""

    def __init__(self, tick):
        self.tick, self.cond = tick, threading.Condition()
        self.t, self.stop = None, False
        self.calls = self.ticks = 0  # сколько раз звали at и сколько раз мир шагнул
        self.warned = False
        self.thread = threading.Thread(target=self._run, name="world", daemon=True)
        self.thread.start()

    sync = False  # True — такт тут же, в потоке микрофона (тесты пути данных, где микрофон быстрее жизни)

    def at(self, t):
        """Время сессии t, с: мир догонит его, когда освободится. Микрофон не ждёт."""
        if self.sync:
            self.calls, self.ticks = self.calls + 1, self.ticks + 1
            self.tick(t)
            return
        with self.cond:
            self.t, self.calls = t, self.calls + 1
            self.cond.notify()

    @property
    def skipped(self):
        """Сколько тактов микрофона мир пропустил (их время догнал следующим кадром)."""
        return self.calls - self.ticks

    def _run(self):
        while True:
            with self.cond:
                while self.t is None and not self.stop:
                    self.cond.wait()
                if self.t is None:
                    return
                t, self.t = self.t, None
            try:
                self.tick(t)
            except Exception:  # кадр мира упал — тревога, мир живёт дальше (а не тихо замер)
                log.exception("мир: кадр %.1f с упал", t)
            self.ticks += 1
            if not self.warned and self.calls >= 20 and self.skipped / self.calls >= WARN_SHARE:
                self.warned = True
                log.warning(
                    "мир не успевает за микрофоном: пропущено %d из %d кадров глаз (слух не ждёт)",
                    self.skipped,
                    self.calls,
                )

    def close(self):
        """Дождаться последнего такта и остановить поток."""
        with self.cond:
            self.stop = True
            self.cond.notify()
        self.thread.join()
        if self.calls:
            log.info("мир: %d кадров глаз из %d тактов микрофона", self.ticks, self.calls)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
