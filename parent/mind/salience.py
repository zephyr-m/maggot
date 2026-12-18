"""Сеть значимости первой головы и выбор игры (ZEP-28, спека §5, §10, §14).

Потенциал внимания (Salience). Сверху над головами стоит сеть значимости (§5): она
решает, что из потока попадает в рабочую память (ZEP-27), а потом станет переключателем
режимов между головами. Закладывается в первую голову до почкования (ZEP-17): из неё
потом отпочкуются подсознание (вниз) и сознание (вверх).

Значимость кадра (потенциал) складывается из трёх сигналов, все без внешней награды:
  * удивление — ошибка ожидания родительской метакогниции в единицах τ (Parent.tau), сжатая log(1 + e/τ),
    чтобы один взрыв ошибки не глушил всё остальное;
  * неуверенность первой головы — энтропия её p (ConfidenceHead.prob) в битах:
    0 — голова уверена в любую сторону, 1 — p = 0.5, «не знаю»;
  * ценность SEEKING (parent/seeking.py): прогресс + удивление/n.
Порог допуска адаптивный: скользящее среднее + k·разброс потенциала (как привыкание:
привычное перестаёт проходить в рабочую память, выделяется только непривычное).

Арбитраж режимов (Daw, Niv & Dayan 2005, https://doi.org/10.1038/nn1560): из нескольких
контроллеров ведёт тот, чья неуверенность меньше. Пока голова одна, ведёт она;
после почкования (ZEP-17) сюда встанут подсознание и сознание.

Выбор игры (GameChoice): игра — латентная причина ситуации (latent cause inference,
Gershman, Blei & Niv 2010, https://doi.org/10.1037/a0017808), в малодисперсном пределе
китайского ресторана это DP-means (Kulis & Jordan 2012, https://arxiv.org/abs/1111.0352):
ситуация идёт в ближайшую известную игру, а если та дальше λ, заводится новая.
Конфликт авторов (§9.4) — сигнал, что старая игра не объясняет ситуацию: заводится
новая игра, даже если ситуация похожа. Номер игры — регион для SEEKING (прогресс
меряется внутри игры). Конкретные игры не зашиваются (§10): механизм их называет,
содержание приходит из опыта.

Выбора действия до рождения нет (§5): значимость только решает, что заметить и запомнить.
"""

import numpy as np

from worlds.prenatal.womb import body_of


def uncertainty(p):
    """Неуверенность головы: энтропия Бернулли p в битах (0 — уверена, 1 — p = 0.5)."""
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def arbitrate(uncertainties):
    """Какой режим ведёт: тот, чья неуверенность меньше (Daw et al. 2005).

    uncertainties — {режим: неуверенность}. Пока голова одна, ведёт она."""
    if not uncertainties:
        raise ValueError("нет ни одного режима")
    return min(uncertainties, key=uncertainties.get)


class Salience:
    def __init__(self, tau, weights=(1.0, 1.0, 1.0), k=1.0, decay=0.95, warmup=4):
        """tau — τ родительской метакогниции; weights — веса (удивление, неуверенность, ценность SEEKING);
        k — сколько разбросов над средним нужно для допуска; decay — затухание
        скользящих среднего и разброса; warmup — первые кадры только копят статистику."""
        self.tau, self.w = float(tau), np.asarray(weights, float)
        self.k, self.decay, self.warmup = k, decay, warmup
        self.reset()

    def reset(self):
        self.n, self.mean, self.var = 0, 0.0, 0.0

    @property
    def threshold(self):
        return self.mean + self.k * np.sqrt(self.var)

    def potential(self, err, p=None, value=0.0):
        """Потенциал внимания кадра. p=None — головы ещё нет, неуверенности не добавляет."""
        u = 0.0 if p is None else float(uncertainty(p))
        return float(self.w @ [np.log1p(float(err) / self.tau), u, float(value)])

    def observe(self, err, p=None, value=0.0):
        """Учесть кадр: ошибку родительской метакогниции, p головы, ценность SEEKING. Возвращает сигналы."""
        s, thr = self.potential(err, p, value), self.threshold
        admit = self.n >= self.warmup and s > thr
        self.n += 1
        d = s - self.mean
        self.mean += (1 - self.decay) * d
        self.var = self.decay * (self.var + (1 - self.decay) * d * d)
        return {"potential": s, "admit": admit, "threshold": thr}


def _unit(v):
    return v / (np.linalg.norm(v) + 1e-8)


def situation(parent, clip):
    """Вектор ситуации клипа глазами родительской метакогниции: [среднее состояние, средний модуль сдвига],
    каждая половина нормирована. Родительская метакогниция только смотрит (Parent.frozen)."""
    with parent.frozen():
        for f, b in zip(clip, body_of(clip), strict=True):
            parent.step(f, b)
        R = np.array(parent.rs)
    return np.concatenate([_unit(R.mean(0)), _unit(np.abs(np.diff(R, axis=0)).mean(0))])


class GameChoice:
    def __init__(self, lam=1.0):
        """lam — радиус игры: ситуация дальше lam от всех игр заводит новую (DP-means)."""
        self.lam = lam
        self.centers, self.counts = [], []

    def __len__(self):
        return len(self.centers)

    def choose(self, x, conflict=False):
        """Назвать игру для ситуации x (номер). conflict — авторы спорят (§9.4): новая игра."""
        x = np.asarray(x, float)
        if self.centers and not conflict:
            d = np.linalg.norm(np.array(self.centers) - x, axis=1)
            g = int(d.argmin())
            if d[g] <= self.lam:
                self.counts[g] += 1
                self.centers[g] += (x - self.centers[g]) / self.counts[g]
                return g
        self.centers.append(x.copy())
        self.counts.append(1)
        return len(self.centers) - 1
