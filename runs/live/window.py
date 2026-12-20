"""Окно живого разговора (ZEP-92, ZEP-95, ZEP-100): Rerun — свой или во вкладке браузера (ZEP-114).

Своё окно Rerun клики назад не шлёт; во вкладке браузера (gradio-rerun, готовый компонент Rerun для
Gradio) приходит событие selection_change: мама кликнула предмет в 3D — это «мамин взгляд» (решение
Zephyr 20.12). Данные идут в браузер потоком rrd (rr.binary_stream).
"""

import logging
import threading
import time

import numpy as np

from worlds.postnatal.mother.words import WORDS

HINT = "Говори про предмет на экране, как с малышом."
MIC = {
    False: "🎙️ Микрофон слушает — нажми, чтобы выключить",
    True: "🔇 Микрофон выключен — нажми, чтобы включить",
}  # надпись кнопки по mute.on (ZEP-131)
BIG = 4  # во сколько раз увеличить кадр 64×64, чтобы его было видно
FOVY = 60.0  # угол зрения глаза по вертикали, градусы (worlds/room3d: camera fovy)
THINGS = "комната/предметы"  # предметы в 3D: комната/предметы/<имя>
GAZE = "комната/мамин_взгляд"
BABY = "комната/малыш"  # сам Maggot: выделен кликом — мама обнимает (ZEP-115)
FLUSH = 0.2  # с между порциями потока во вкладку браузера
DB_FLOOR = 100.0  # дБ: спектр голоса — громкость полосы над этим порогом тишины
NEAR = 0.25  # м: клик по полу рядом с предметом — тоже про него (точка предмета мала для мыши)


def picked(items, things=None):
    """Имя предмета из выбора в окне (selection_change): кликнутый предмет, а клик рядом (по полу) —
    ближайший предмет things {имя: где} не дальше NEAR; иначе None."""
    for i in reversed(items):
        if i.type != "entity":
            continue
        path = i.entity_path.strip("/")
        if path.startswith(THINGS + "/"):
            return path.split("/")[-1]
        if i.position is not None and things:
            name, where = min(things.items(), key=lambda kv: np.linalg.norm(np.subtract(kv[1], i.position)))
            if np.linalg.norm(np.subtract(where, i.position)) <= NEAR:
                return name
    return None


def hugged(items):
    """Выделен ли сам Maggot (сущность BABY): пока выделен — мама обнимает (ZEP-115)."""
    return any(i.type == "entity" and i.entity_path.strip("/") == BABY for i in items)


class Mute:
    """Выключатель микрофона (on — выключен): кнопка во вкладке (ZEP-131), а в --native — Enter в
    терминале (keys). Выключенный микрофон пишет тишину (время идёт)."""

    def __init__(self, keys=None):
        self.on = False
        if keys is not None:
            threading.Thread(target=self._listen, args=(keys,), daemon=True).start()

    def toggle(self):
        self.on = not self.on
        return self.on

    def _listen(self, keys):
        for _ in keys:
            self.toggle()


def mic_switch(mute):
    """Нажата кнопка микрофона (ZEP-131): переключить mute; вернуть надпись нового состояния."""
    muted = mute.toggle()
    return MIC[muted]


def browser(view, run, point, hug, mute):
    """Окно во вкладке браузера (gradio-rerun): кнопка «Начать» запускает run() в своём потоке
    и льёт поток окна view; кнопка микрофона — mute (ZEP-131); клик по предмету — point(имя),
    выделен сам Maggot — hug(True)."""
    import gradio as gr  # noqa: PLC0415 — группа mother
    from gradio_rerun import Rerun as Viewer  # noqa: PLC0415
    from gradio_rerun.events import SelectionChange  # noqa: PLC0415

    def start():
        done = threading.Thread(target=run, daemon=True)
        done.start()
        while done.is_alive():
            time.sleep(FLUSH)
            yield view.stream.read()
        yield view.stream.read()

    def switch():
        label = mic_switch(mute)
        return gr.Button(value=label)

    def pick(evt: SelectionChange):
        hug(hugged(evt.payload.items))
        name = picked(evt.payload.items, getattr(view, "things", None))
        if name is not None:
            point(name)

    with gr.Blocks(title="Maggot") as page:
        gr.Markdown(
            f"### {HINT} Кликни по предмету — Maggot посмотрит туда, куда ты показываешь. Кликни по самому Maggot — обнимешь его."
        )
        with gr.Row():
            go = gr.Button("Начать разговор", variant="primary")
            mic = gr.Button(MIC[mute.on])
        window = Viewer(streaming=True, height=900)
        go.click(start, outputs=[window])
        mic.click(switch, outputs=[mic])
        window.selection_change(pick)
    page.launch(inbrowser=True)


class Rerun:
    """Окно Rerun (ZEP-95): четыре понятные панели, всё на шкале «сессия» в секундах."""

    def __init__(self, name="maggot", room=False, web=False):
        import rerun as rr  # noqa: PLC0415 — ставится у того, кто говорит (группа mother)
        import rerun.blueprint as rrb  # noqa: PLC0415

        self.rr, self.t = rr, 0.0
        rr.init(name, spawn=not web)
        self.stream = rr.binary_stream() if web else None  # web: поток rrd во вкладку браузера
        rr.send_blueprint(
            rrb.Blueprint(
                rrb.Grid(
                    rrb.TextDocumentView(origin="сейчас", name="Сейчас на сцене"),
                    self._eyes(rrb)
                    if room
                    else rrb.Spatial2DView(origin="сцена", name="Что видят его глаза (64×64)"),
                    rrb.Vertical(
                        rrb.BarChartView(origin="спектр", name="Он слышит: спектр твоего голоса"),
                        rrb.TimeSeriesView(origin="голос", name="Твой голос: громкость"),
                        rrb.TextLogView(origin="услышал", name="Ты сказал"),
                        rrb.TextLogView(origin="повторил", name="Он повторил"),
                        rrb.TextLogView(origin="тревога", name="⚠️ Тревога: что сломалось"),
                    ),
                    rrb.Vertical(
                        rrb.TextDocumentView(origin="ждёт", name="Какое слово он ждёт"),
                        rrb.TextDocumentView(origin="жизнь", name="Жизнь: что он знает"),
                        rrb.TimeSeriesView(origin="связь", name="Связь слово ↔ предмет"),
                        rrb.TimeSeriesView(origin="тяга", name="Тяга к маме (объятие — кликни по нему)"),
                    ),
                ),
                collapse_panels=True,
            )
        )

        if room:
            rr.log("комната", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
            rr.log(
                "комната/пол", rr.Boxes3D(half_sizes=[[1.5, 1.5, 0.001]], colors=[[90, 140, 70]]), static=True
            )

    @staticmethod
    def _eyes(rrb):
        """Панель 3D (ZEP-100): левый и правый глаз сверху, сцена сбоку с лучом взгляда снизу."""
        return rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial2DView(origin="комната/левый", name="Левый глаз"),
                rrb.Spatial2DView(origin="комната/правый", name="Правый глаз"),
            ),
            rrb.Spatial3DView(origin="комната", name="Сбоку: куда он смотрит"),
        )

    def room(self, eyes, poses, origin, point, things):
        """Оба глаза (кадр в своей позе — rr.Pinhole), луч взгляда (rr.Arrows3D) и предметы."""
        rr = self.rr
        h, w = eyes.shape[1:3]
        f = h / 2 / np.tan(np.radians(FOVY) / 2)
        for side, img, (pos, mat) in zip(("левый", "правый"), eyes, poses, strict=True):
            rr.log(f"комната/{side}", rr.Transform3D(translation=pos, mat3x3=mat))
            pin = rr.Pinhole(focal_length=f, width=w, height=h, camera_xyz=rr.ViewCoordinates.RUB)
            rr.log(f"комната/{side}", pin, rr.Image(img))
        rr.log(
            "комната/взгляд", rr.Arrows3D(origins=[origin], vectors=[point - origin], colors=[[255, 200, 0]])
        )
        self.things = things  # где предметы сейчас: клик рядом — про ближайший
        rr.log(BABY, rr.Points3D([origin], labels=["Maggot"], radii=0.08, colors=[[120, 170, 255]]))
        for name, where in things.items():  # каждый предмет — своя сущность: клик даёт его имя
            rr.log(f"{THINGS}/{name}", rr.Points3D([where], labels=[name], radii=0.06))

    def dream(self, eyes):
        """Сон (ZEP-134): кадр сна обоих глаз — в окна глаз, пока он спит."""
        for side, img in zip(("левый", "правый"), eyes, strict=True):
            self.rr.log(f"комната/{side}", self.rr.Image(img))

    def longing(self, level):
        self.rr.log("тяга", self.rr.Scalars(level))

    def mother(self, where):
        """Мамин взгляд (ZEP-114): метка у предмета, на который она показала; None — убрать."""
        if where is None:
            self.rr.log(GAZE, self.rr.Clear(recursive=False))
            return
        self.rr.log(
            GAZE, self.rr.Points3D([where], labels=["мамин взгляд"], radii=0.07, colors=[[255, 80, 160]])
        )

    def at(self, t):
        self.t = t
        self.rr.set_time("сессия", duration=t)

    def now(self, caption, muted):
        mic = "🔇 микрофон выключен" if muted else "🎙️ микрофон слушает"
        text = f"# {caption}\n\n{mic}\n\n{HINT}"
        self.rr.log("сейчас", self.rr.TextDocument(text, media_type="text/markdown"))

    def scene(self, frame):
        big = np.kron(np.clip(frame, 0, 1), np.ones((BIG, BIG)))
        self.rr.log("сцена", self.rr.Image((big * 255).astype(np.uint8)))

    def level(self, rms, bands):
        self.rr.log("голос", self.rr.Scalars(rms))
        db = np.clip(20 * np.log10(np.asarray(bands) + 1e-9) + DB_FLOOR, 0, None)  # дБ над тишиной
        self.rr.log("спектр", self.rr.BarChart(db))

    def heard(self, text):
        self.rr.log("услышал", self.rr.TextLog(text))

    def said(self, text):
        self.rr.set_time("сессия", duration=self.t)  # голос пишет из своего потока: время — своё (ZEP-125)
        self.rr.log("повторил", self.rr.TextLog(text))

    def alarm(self, text):
        """Тревога (питч целостности, диск А): сбой виден в окне, а не только в терминале."""
        self.rr.log("тревога", self.rr.TextLog(text, level="WARN"))

    def vitals(self, text):
        """Панель «Жизнь» (ZEP-125): день, запись, слова и как он их узнаёт, повторы, тяга."""
        self.rr.log("жизнь", self.rr.TextDocument(text, media_type="text/markdown"))

    def expects(self, probs):
        top = np.argsort(probs)[::-1][:3]
        text = "\n".join(f"- **{WORDS[i]}** — {probs[i] * 100:.0f} %" for i in top)
        self.rr.log(
            "ждёт",
            self.rr.TextDocument(f"{text}\n\nСлучайно: {100 / len(WORDS):.0f} %", media_type="text/markdown"),
        )

    def bond(self, word, p):
        self.rr.log(f"связь/{word}", self.rr.Scalars(p))


class Alarm(logging.Handler):
    """Одна тревога живого режима (питч целостности, диск А): всё, что пишется в журнал `maggot`
    с уровнем WARNING и выше (переполнение микрофона, упавший поток, отказ записи), — в окно (view.alarm)
    строкой «⚠️ …». Полный текст с трассировкой — в файл журнала (FileHandler, см. alarms)."""

    def __init__(self, view):
        super().__init__(logging.WARNING)
        self.view = view

    def emit(self, record):
        try:
            self.view.alarm(f"⚠️ {record.getMessage()}")
        except Exception:  # окно закрыто: тревога остаётся в файле
            self.handleError(record)


def alarms(view, path):
    """Журнал `maggot` → окно и файл path; сбой любого потока (threading.excepthook) — тоже тревога."""
    log = logging.getLogger("maggot")
    log.setLevel(logging.INFO)
    log.handlers = [Alarm(view), logging.FileHandler(path, encoding="utf-8")]
    log.handlers[1].setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s: %(message)s"))

    def crashed(args):
        log.error(
            "поток «%s» упал: %r",
            args.thread.name if args.thread else "?",
            args.exc_value,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    threading.excepthook = crashed
    return log
