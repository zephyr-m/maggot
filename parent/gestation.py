"""Вынашивание: один жизненный цикл родительской метакогниции от зачатия до рождения (ZEP-37).

Срок (spec/mental_age.md, GESTATION): неделя 0 = зачатие (инициализация родительской метакогниции),
BIRTH = 38 нед — рождение. Родительская метакогниция растёт по календарю CALENDAR: на каждой неделе
календаря она доживает в утробе свою долю жизни (доза растёт со сроком линейно,
к почкованию, BUD_WEEK = 36 нед, — полная доза Parent.fit; с 36 нед она застыла). Пространственный и временной элементы растут
вместе, кусками, а не по очереди.

Это единственный путь вырастить родительскую метакогницию. Вехи берут родительскую метакогницию при рождении (born),
УЗИ — срезы на неделях того же пути (gestate). Календарь не зависит от того,
какие недели смотрят: родительская метакогниция при рождении одна и та же у вех и у УЗИ.
Неделю срока родительская метакогниция знает (week): с 4 нед на ней закладываются места
голов (heads/nest.py, ZEP-63), почкование — на 36 нед (ZEP-17).

Утроба плода (womb_of, ZEP-44): мир утробы с толчками извне, а в петле тела — спинной мозг
этого плода (spine.reflex.fetal_arc). Он вырастает на своём лепете до опыта утробы
(рефлекс отдёргивания у плода — с ~8 нед, раньше первой дозы родительской метакогниции; гипотеза Г7 питча
почкования), поэтому весь опыт утробы прожит уже с рефлексом: копия команды — после
рефлекса, а что дуга почувствовала, лежит рядом с кадрами (clip.felt).
"""

import copy

from parent.parent import Parent
from parent.seeking import Seeking
from spine.reflex import fetal_arc
from worlds.prenatal import womb

BIRTH = 38
BUD_WEEK = 36  # почкование (ZEP-17): к нему родительская метакогниция дорастает и застывает
CALENDAR = (
    0,
    4,
    8,
    12,
    16,
    20,
    24,
    27,
    30,
    32,
    34,
    36,
    38,
)  # недели, на которых родительская метакогниция доучивается
FULL_SPACE, FULL_TIME = 30, 60  # полная доза утробы: эпохи пространства и времени к рождению


def dose(week):
    """(эпохи пространства, эпохи времени), прожитые к неделе week. Полная доза — к почкованию
    (BUD_WEEK): дальше растут только головы, родительская метакогниция застыла (гипотеза Г8 питча)."""
    f = min(max(week, 0), BUD_WEEK) / BUD_WEEK
    return round(FULL_SPACE * f), round(FULL_TIME * f)


def womb_of(seed, world=None, **kw):
    """Опыт утробы плода seed: мир world (по умолчанию seed) прожит с его спинным мозгом
    в петле тела. kw — как у womb.womb_clips (размеры, каналы, пропуск канала)."""
    return womb.womb_clips(seed if world is None else world, loop=fetal_arc(seed), **kw)


def gestate(seed, clips=None, weeks=CALENDAR):
    """Растить родительскую метакогницию сида по календарю; отдаёт (неделя, копия родительской метакогниции) для каждой недели из weeks.

    clips — опыт утробы (по умолчанию womb_of(seed)). weeks — только какие срезы
    отдать; рост от них не зависит."""
    unknown = set(weeks) - set(CALENDAR)
    if unknown:
        raise ValueError(f"недель {sorted(unknown)} нет в календаре {CALENDAR}")
    clips = womb_of(seed) if clips is None else clips
    t = Parent(seed)
    done_s = done_t = 0
    for i, w in enumerate(CALENDAR):
        if w > max(weeks):
            return
        s, tm = dose(w)
        if s > done_s or tm > done_t:
            t.fit(clips, space_epochs=s - done_s, time_epochs=tm - done_t, seed=seed * 100 + i)
            done_s, done_t = s, tm
        t.week = w
        if w in weeks:
            yield w, copy.deepcopy(t)


def heldout_womb(seed):
    """Отложенная утроба сида: (клипы для настройки, клипы для проверки). Родительская метакогниция их не видела;
    мир другой, а спинной мозг тот же (тот же плод)."""
    return womb_of(seed, seed + 100), womb_of(seed, seed + 200)


def born(seed, clips=None):
    """Родительская метакогниция сида при рождении (неделя BIRTH), с влечением SEEKING (ZEP-36).

    τ влечения — τ родительской метакогниции на отложенной утробе (та же, что у первой головы)."""
    ((_, t),) = gestate(seed, clips, weeks=(BIRTH,))
    t.seeking = Seeking(t.tau(heldout_womb(seed)[0]))
    return t
