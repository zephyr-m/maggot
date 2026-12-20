"""Речь матери (ZEP-33): слова prereg, расписание сцен, запись → расшифровка → привязка → журнал."""

import json
import re
import wave
from collections import Counter
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from prereg.sealed import CONFIRM_SEEDS
from worlds.postnatal.mother import align, journal, record, schedule, transcribe
from worlds.postnatal.mother.__main__ import live, main
from worlds.postnatal.mother.words import WORDS, concept, tokenize

ROOT = Path(__file__).resolve().parents[2]


def test_words_are_prereg_list():
    text = (ROOT / "prereg/PREREGISTRATION.md").read_text()
    block = re.search(r"утверждён автором 18\.12\.2026:\s*(.+?)\n\n", text, re.DOTALL).group(1)
    frozen = [w.strip() for w in block.replace("\n", " ").rstrip(".").split(",")]
    assert list(WORDS) == frozen


@pytest.mark.parametrize(
    ("form", "want"),
    [("мячик", "мяч"), ("мячом", "мяч"), ("кошечку", "кот"), ("котёнка", "кот"), ("собачке", "собака"),
     ("уточку", "утка"), ("часики", "часы"), ("книгу", "книжка"), ("цветочки", "цветок"), ("смотри", None)],
)  # fmt: skip
def test_word_forms_to_concept(form, want):
    assert concept(form) == want


def test_every_concept_known_by_itself():
    assert [concept(w) for w in WORDS] == list(WORDS)


def test_tokenize_drops_punctuation():
    assert tokenize("Смотри, Мячик! По-моему…") == ["смотри", "мячик", "по-моему"]


def test_schedule_contiguous_balanced_and_seeded():
    eps = schedule.make(1001, minutes=30)
    assert eps[0].t0 == 0 and eps[-1].t1 == pytest.approx(1800)
    assert all(a.t1 == b.t0 for a, b in pairwise(eps))
    counts = Counter(c for e in eps for c in e.concepts)
    assert set(counts) == set(WORDS) and max(counts.values()) - min(counts.values()) <= 3
    assert schedule.make(1001, 30) == eps and schedule.make(1002, 30) != eps
    assert schedule.from_json(schedule.to_json(eps)) == eps


def test_sealed_seeds_refused():
    with pytest.raises(ValueError, match="запечатан"):
        schedule.make(CONFIRM_SEEDS[0], minutes=1)


def _eps():
    return [
        schedule.Episode(0, 0.0, 5.0, ("мяч",), "катится"),
        schedule.Episode(1, 5.0, 10.0, ("кот", "чашка"), "прячется"),
    ]


def _w(text, t0, t1):
    return transcribe.Word(text, t0, t1, 0.9)


def test_align_grounds_words_in_episode():
    words = [_w("Смотри,", 1.0, 1.4), _w("мячик!", 1.5, 2.0), _w("Кошечка", 5.2, 5.9), _w("мяч", 6.0, 6.4)]
    toks = align.align(words, _eps())
    assert [t.episode for t in toks] == [0, 0, 1, 1]
    assert [t.concept for t in toks] == [None, "мяч", "кот", "мяч"]
    assert [t.in_view for t in toks] == [False, True, True, False]  # мяч во 2-м эпизоде не виден
    assert align.scene_pairs(toks) == [("мяч", 0), ("кот", 1)]
    assert align.token_stream(toks) == ["смотри", "мячик", "кошечка", "мяч"]


def test_align_lag_and_outside():
    toks = align.align([_w("кот", 5.0, 5.4), _w("всё", 12.0, 12.5)], _eps())
    assert toks[0].episode == 0  # середина 5,2 с минус задержка 0,3 с: мать ещё про мяч
    assert toks[1].episode == -1


class _Mic:
    """Фальшивый микрофон: тон, блоки по 0,1 с."""

    def __iter__(self):
        while True:
            yield (1000 * np.sin(np.arange(record.BLOCK) / 5)).astype(np.int16)


class _Screen:
    def __init__(self):
        self.shown = []

    def show(self, episode, t, total):
        self.shown.append((episode.i if episode else None, round(t, 1), total))


class _Whisper:
    """Фальшивый Whisper: отдаёт заранее заданные слова с метками."""

    def __init__(self, words):
        self.words = words

    def transcribe(self, path, **kw):
        assert Path(path).exists() and kw["language"] == "ru" and kw["word_timestamps"]
        ws = [SimpleNamespace(word=f" {t}", start=a, end=b, probability=0.8) for t, a, b in self.words]
        return [SimpleNamespace(words=ws)], None


def _session(root, name, seed, minutes, words):
    eps = schedule.make(seed, minutes)
    screen = _Screen()
    meta_path = record.record(root / name, seed, eps, _Mic(), screen)
    assert [s[0] for s in screen.shown] == [e.i for e in eps] + [None]
    target = eps[0].concepts[0]
    said = [(target, 1.0, 1.5), *words]
    transcribe.save(root / name, transcribe.transcribe(root / name / "voice.wav", _Whisper(said)))
    return meta_path, eps


def test_pipeline_record_transcribe_align_journal(tmp_path):
    meta_path, eps = _session(tmp_path, "s001", 1001, 0.5, [("ну", 2.0, 2.2)])
    meta = json.loads(meta_path.read_text())
    assert meta["duration_s"] == pytest.approx(30, abs=0.11)
    with wave.open(str(tmp_path / "s001/voice.wav")) as w:
        assert w.getframerate() == record.RATE and w.getnframes() == round(meta["duration_s"] * record.RATE)
    _session(tmp_path, "s002", 1002, 0.25, [])
    for s in ("s001", "s002"):
        assert main(["align", str(tmp_path / s)]) == 0
    assert main(["journal", str(tmp_path)]) == 0
    j = json.loads((tmp_path / "journal.json").read_text())
    tot = j["total"]
    assert [r["session"] for r in j["sessions"]] == ["s001", "s002"]
    assert tot["experience_h"] == pytest.approx(0.75 / 60, abs=1e-4)
    assert tot["speech_h"] == pytest.approx((0.5 + 0.2 + 0.5) / 3600)
    assert tot["n_words"] == 3 and sum(tot["in_view"].values()) == 2
    assert tot["budget_left_h"] == pytest.approx(journal.BUDGET_H - tot["experience_h"])
    assert align.scene_pairs(align.load(tmp_path / "s001")) == [(eps[0].concepts[0], 0)]


def test_budget_refuses_session_past_61h(tmp_path):
    (tmp_path / "old").mkdir()
    (tmp_path / "old/session.json").write_text(json.dumps({"duration_s": 60.5 * 3600}))
    assert journal.check_budget(tmp_path, 30) == pytest.approx(0)
    with pytest.raises(ValueError, match="бюджет"):
        journal.check_budget(tmp_path, 31)


class _Talk:
    """Фальшивый микрофон живого режима: фразы (тон) и паузы (тишина) по расписанию, с."""

    def __init__(self, plan):
        self.plan = plan  # [(речь?, секунды)]

    def __iter__(self):
        for loud, sec in self.plan:
            for _ in range(round(sec * record.RATE / record.BLOCK)):
                yield (loud * 1000 * np.sin(np.arange(record.BLOCK) / 5)).astype(np.int16)
        while True:
            yield np.zeros(record.BLOCK, np.int16)


def _energy(audio, rate):
    """Фальшивый VAD: речь — блоки 0,1 с с громкостью выше порога."""
    loud = [
        i for i in range(0, len(audio), record.BLOCK) if np.abs(audio[i : i + record.BLOCK]).mean() > 0.01
    ]
    return [(loud[0] / rate, (loud[-1] + record.BLOCK) / rate)] if loud else []


def test_whisper_on_cuda_when_driver_and_libs_load(tmp_path, monkeypatch):
    """Драйвер NVIDIA есть, cuBLAS и cuDNN грузятся — Whisper считается на карте (ZEP-143)."""
    driver = tmp_path / "version"
    driver.write_text("NVRM 580.142")
    built = []
    monkeypatch.setattr(transcribe, "NVIDIA", driver)
    monkeypatch.setattr(transcribe.ctypes, "CDLL", lambda lib: lib)
    monkeypatch.setattr(transcribe, "WhisperModel", lambda size, **kw: built.append(kw))
    transcribe.load_model("small")
    assert built == [{"device": "cuda", "compute_type": "int8_float16"}]


def test_whisper_falls_back_to_cpu_and_says_why(tmp_path, monkeypatch):
    """Нет драйвера или библиотеки не грузятся — CPU, а не падение посреди разговора (ZEP-143)."""
    monkeypatch.setattr(transcribe, "NVIDIA", tmp_path / "нет")
    assert transcribe.device() == ("cpu", "int8", "нет драйвера NVIDIA")
    driver = tmp_path / "version"
    driver.write_text("NVRM 580.142")
    monkeypatch.setattr(transcribe, "NVIDIA", driver)

    def missing(lib):
        raise OSError(lib)

    monkeypatch.setattr(transcribe.ctypes, "CDLL", missing)
    where, compute, why = transcribe.device()
    assert (where, compute) == ("cpu", "int8")
    assert "libcublas.so.12" in why


class _Phrases:
    """Фальшивый Whisper живого режима: на фразу (массив) — одно слово по её длине."""

    def __init__(self, texts):
        self.texts, self.lengths = list(texts), []

    def transcribe(self, audio, **kw):
        assert audio.dtype == np.float32 and kw["language"] == "ru" and kw["word_timestamps"]
        hinted = set(kw["hotwords"].split())
        assert hinted == set(WORDS)  # подсказка словаря — все 22 слова (ZEP-94)
        self.lengths.append(len(audio) / record.RATE)
        w = SimpleNamespace(word=f" {self.texts.pop(0)}", start=0.0, end=0.5, probability=0.9)
        return [SimpleNamespace(words=[w])], None


def test_live_words_at_once_with_session_times(tmp_path):
    """Живой режим: фраза за фразой сразу в Whisper, метки слов — на шкале сессии, без записи заранее."""
    from worlds.postnatal.mother.__main__ import live  # noqa: PLC0415

    eps = schedule.make(1001, 0.5)
    target = eps[0].concepts[0]
    heard = []
    model = _Phrases([target, "ну"])
    talk = _Talk([(0, 1.0), (1, 1.0), (0, 2.0), (1, 1.5)])  # речь 1–2 с и 4–5,5 с
    listener = record.Listener(model, hear=heard.append, speech=_energy)
    live(tmp_path / "s001", 1001, 0.5, talk, _Screen(), listener)
    assert [w.text for w in heard] == [target, "ну"]
    assert 1.0 <= heard[0].t0 < 2.0  # слово — в своей фразе, на шкале сессии
    assert 4.0 <= heard[1].t0 < 5.5
    assert max(model.lengths) < record.LONGEST
    assert [w.text for w in transcribe.load(tmp_path / "s001")] == [target, "ну"]
    assert align.scene_pairs(align.load(tmp_path / "s001")) == [(target, 0)]


def test_live_session_counts_like_record(tmp_path):
    """Живая сессия лежит в том же виде, что запись: журнал и бюджет 61 ч её считают."""
    from worlds.postnatal.mother.__main__ import live  # noqa: PLC0415

    _session(tmp_path, "s001", 1001, 0.25, [])
    assert main(["align", str(tmp_path / "s001")]) == 0
    listener = record.Listener(_Phrases(["мяч"]), hear=lambda w: None, speech=_energy)
    live(tmp_path / "s002", 1002, 0.25, _Talk([(1, 1.0)]), _Screen(), listener)
    keys = [set(json.loads((tmp_path / s / "session.json").read_text())) for s in ("s001", "s002")]
    assert keys[0] == keys[1]
    j = journal.journal(tmp_path)
    assert [r["session"] for r in j["sessions"]] == ["s001", "s002"]
    assert j["total"]["experience_h"] == pytest.approx(0.5 / 60, abs=1e-4)
    assert journal.recorded_h(tmp_path) == pytest.approx(j["total"]["experience_h"])


class _Cut:
    """Микрофон, который обрывают посреди сессии (Ctrl+C в окне без вкладки, ZEP-131)."""

    def __init__(self, blocks):
        self.blocks = blocks

    def __iter__(self):
        for _ in range(self.blocks):
            yield (1000 * np.sin(np.arange(record.BLOCK) / 5)).astype(np.int16)
        raise KeyboardInterrupt


def test_early_exit_keeps_session_words_and_grounded(tmp_path):
    """Given сессию оборвали на 3 с, When выход, Then session.json, words.json и grounded.json на диске."""
    eps = schedule.make(1001, 0.5)
    said = [transcribe.Word(eps[0].concepts[0], 1.0, 1.4, 0.9)]

    class _Heard:  # живой Whisper: слова уже услышаны
        words = said

        def __call__(self, block):
            pass

        def close(self):
            pass

    with pytest.raises(KeyboardInterrupt):
        live(tmp_path / "s001", 1001, 0.5, _Cut(30), _Screen(), _Heard())
    meta = json.loads((tmp_path / "s001/session.json").read_text())
    assert meta["duration_s"] == pytest.approx(3.0, abs=0.11)
    assert [w.text for w in transcribe.load(tmp_path / "s001")] == [eps[0].concepts[0]]
    assert align.scene_pairs(align.load(tmp_path / "s001")) == [(eps[0].concepts[0], 0)]


def test_second_run_with_same_folder_gets_next(tmp_path):
    """Given s001 уже записана, When снова запуск с s001, Then сессия идёт в s002 и s001 цела."""
    assert journal.fresh(tmp_path / "s001") == tmp_path / "s001"
    (tmp_path / "s001").mkdir()
    (tmp_path / "s001/session.json").write_text("{}")
    assert journal.fresh(tmp_path / "s001") == tmp_path / "s002"
