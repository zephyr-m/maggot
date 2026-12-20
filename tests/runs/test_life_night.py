"""Ночь после сессии (ZEP-120): подсознание учит образ дня и снит из него, связка слов проигрывает день."""

import numpy as np

from heads.binding import Words
from heads.subconscious import Dreamer
from runs import live
from runs.live import life as L
from tests.runs.test_life import with_heads
from worlds.postnatal.mother.words import WORDS

DIM = 8


def _day(rng):
    """Сессия: 6 понятий, у каждого своя сцена; мама называет каждое дважды."""
    scenes = {w: rng.normal(size=DIM) for w in WORDS[:6]}
    head = Words(DIM, 0)
    for _ in range(2):
        for w, x in scenes.items():
            head.learn([w], x + 0.1 * rng.normal(size=DIM), steps=1)
    return head, scenes


def _known(head, scenes):
    return np.mean([live.probs(head, x)[WORDS.index(w)] for w, x in scenes.items()])


def test_night_keeps_words_of_the_day(tmp_path):
    """Given слова, выученные за сессию, When ночь, Then после неё они узнаются не хуже (Г1 питча),
    и ночь записана в журнал дня."""
    head, scenes = _day(np.random.default_rng(0))
    life = with_heads(tmp_path, {"consciousness/words": head})
    life.lived("s001", 20.0)
    before = _known(head, scenes)
    life.night()
    assert _known(head, scenes) >= before
    assert life.days[-1]["night"] == {"frames": 0, "replay": L.NIGHT_STEPS}


def test_night_learns_image_of_the_day_and_dreams_after_reload(tmp_path):
    """Given подсознание видело кадры дня, When ночь и запись, Then кадры отпущены, образ выучен,
    и после чтения жизни из файла он снит стереокадры того же вида."""
    rng = np.random.default_rng(1)
    dreamer = Dreamer(axes=4)
    for _ in range(10):
        dreamer.see(rng.integers(0, 255, (2, 8, 8, 3), np.uint8))
    life = with_heads(tmp_path, {"subconscious/dreamer": dreamer})
    life.lived("s001", 1.0)
    life.night()
    assert dreamer.day == [] and life.days[-1]["night"]["frames"] == 10
    life.save()
    back = L.Life.open(tmp_path, 1001).get("subconscious/dreamer")
    dreams = back.dream(3, np.random.default_rng(2))
    assert dreams.shape == (3, 2, 8, 8, 3) and dreams.dtype == np.uint8
    with_heads(tmp_path, {"subconscious/dreamer": Dreamer()}).night()  # пустой день — без образа, не падает


def test_night_lets_subconscious_learn_its_day(tmp_path):
    """Given подсознание слышало подсказки дня (такт голов, ZEP-141), When ночь, Then оно их выучило и забыло."""
    life = with_heads(tmp_path)
    life.parts["subconscious"].hear(0.3, 1.0)
    life.night(log=False)
    assert life.parts["subconscious"].heard == [] and life.parts["subconscious"].voice
