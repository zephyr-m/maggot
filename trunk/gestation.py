"""Вынашивание: один жизненный цикл ствола от зачатия до рождения (ZEP-37).

Срок (spec/mental_age.md, GESTATION): неделя 0 = зачатие (инициализация ствола),
BIRTH = 38 нед — рождение. Ствол растёт по календарю CALENDAR: на каждой неделе
календаря он доживает в утробе свою долю жизни (доза растёт со сроком линейно,
к рождению — полная доза Trunk.fit). Пространственный и временной элементы растут
вместе, кусками, а не по очереди.

Это единственный путь вырастить ствол. Вехи берут ствол при рождении (born),
УЗИ — срезы на неделях того же пути (gestate). Календарь не зависит от того,
какие недели смотрят: ствол при рождении один и тот же у вех и у УЗИ.
Сюда же потом лягут закладка голов на 4–5 нед и почкование (ZEP-17).

Утроба плода (womb_of, ZEP-44): мир утробы с толчками извне, а в петле тела — спинной мозг
этого плода (spine.reflex.fetal_arc). Он вырастает на своём лепете до опыта утробы
(рефлекс отдёргивания у плода — с ~8 нед, раньше первой дозы ствола; гипотеза Г7 питча
почкования), поэтому весь опыт утробы прожит уже с рефлексом: копия команды — после
рефлекса, а что дуга почувствовала, лежит рядом с кадрами (clip.felt).
"""

import copy

from spine.reflex import fetal_arc
from trunk.seeking import Seeking
from trunk.trunk import Trunk
from worlds.prenatal import womb

BIRTH = 38
CALENDAR = (0, 4, 8, 12, 16, 20, 24, 27, 30, 32, 34, 36, 38)  # недели, на которых ствол доучивается
FULL_SPACE, FULL_TIME = 30, 60  # полная доза утробы: эпохи пространства и времени к рождению


def dose(week):
    """(эпохи пространства, эпохи времени), прожитые к неделе week."""
    f = min(max(week, 0), BIRTH) / BIRTH
    return round(FULL_SPACE * f), round(FULL_TIME * f)


def womb_of(seed, world=None, **kw):
    """Опыт утробы плода seed: мир world (по умолчанию seed) прожит с его спинным мозгом
    в петле тела. kw — как у womb.womb_clips (размеры, каналы, пропуск канала)."""
    return womb.womb_clips(seed if world is None else world, loop=fetal_arc(seed), **kw)


def gestate(seed, clips=None, weeks=CALENDAR):
    """Растить ствол сида по календарю; отдаёт (неделя, копия ствола) для каждой недели из weeks.

    clips — опыт утробы (по умолчанию womb_of(seed)). weeks — только какие срезы
    отдать; рост от них не зависит."""
    unknown = set(weeks) - set(CALENDAR)
    if unknown:
        raise ValueError(f"недель {sorted(unknown)} нет в календаре {CALENDAR}")
    clips = womb_of(seed) if clips is None else clips
    t = Trunk(seed)
    done_s = done_t = 0
    for i, w in enumerate(CALENDAR):
        if w > max(weeks):
            return
        s, tm = dose(w)
        if s > done_s or tm > done_t:
            t.fit(clips, space_epochs=s - done_s, time_epochs=tm - done_t, seed=seed * 100 + i)
            done_s, done_t = s, tm
        if w in weeks:
            yield w, copy.deepcopy(t)


def heldout_womb(seed):
    """Отложенная утроба сида: (клипы для настройки, клипы для проверки). Ствол их не видел;
    мир другой, а спинной мозг тот же (тот же плод)."""
    return womb_of(seed, seed + 100), womb_of(seed, seed + 200)


def born(seed, clips=None):
    """Ствол сида при рождении (неделя BIRTH), с влечением SEEKING (ZEP-36).

    τ влечения — τ ствола на отложенной утробе (та же, что у первой головы)."""
    ((_, t),) = gestate(seed, clips, weeks=(BIRTH,))
    t.seeking = Seeking(t.tau(heldout_womb(seed)[0]))
    return t
