"""Родительская метакогниция стадии 1: кодировщик + предсказатель следующего кадра из элементов различения.

Устройство (все уровни передают наверх только ошибку):
  * пространственный элемент различения (DiffElement): кадр x_t → состояние r_t,
    ошибка e_t = x_t − W r_t. Это кодировщик родительской метакогниции.
  * временной элемент: из r_t, r_{t−1} ожидает r̂_{t+1} (малая сеть, 1 скрытый слой).
    Ожидание r̂ служит априорным для вывода следующего r (predictive coding во времени),
    а кадр ожидается как x̂_{t+1} = W r̂_{t+1}.
  * быстрая память (FastMemory): поправки к ожиданию кадра, привязанные к недавнему
    контексту, как быстрые веса (Ba et al. 2016) с гауссовой избирательностью ключа.
    Даёт стимул-специфичное привыкание (SSA): повтор того же стимула ожидается всё
    точнее, а новый стимул поправок не получает. Стирается после утробы.

  * поток «где» (parent/where.py): латеральное торможение → свой элемент различения.
    Его состояния — это пространство родительской метакогниции для сравнения клипов по последствиям
    (веха 1.2): куда что сдвинулось, а не как выглядит.

  * телесный вход (каналы ZEP-21, worlds/prenatal/womb.py): копия команды c_t (эфферентная копия)
    и ощущения s_t (проприоцепция dx, dy, опора; сердце матери). Временной элемент
    получает [r_t, r_{t−1}, s_t, c_{t+1}] и ожидает [r_{t+1}, s_{t+1}]: копия команды
    говорит, куда сдвинется картинка и тело, а ритм учит ждать следующий удар.
    Ошибка ожидания ощущений (body_errs) — сверка команды с ощущением: малая значит
    «это сделал я», большая — внешнее событие. Нет телесного входа — нули.

  * что почувствовал спинной мозг (ZEP-44, spine/reflex.py): вектор FELT на кадр —
    рефлекс, «больно», событие гнезда сознания, валентность. Родительская метакогниция его не предсказывает
    и на нём не учится: хранит журнал (felts) и кладёт валентность в ценность (§13).

Медленные веса в step по умолчанию не учатся (online_lr=0): днём учится только быстрая
память, медленное — в утробе и во сне (Complementary Learning Systems, McClelland 1995).

Протокол предсказателя (milestones.baselines.rivals): reset(), step(frame, body=None, felt=None) -> MSE, learning.
Протокол кодировщика (веха 1.2): embed(clip) -> вектор.
"""

import copy
import hashlib
from contextlib import contextmanager

import numpy as np

from parent.element import DiffElement
from parent.where import where_code
from spine.reflex import FELT
from worlds.prenatal.womb import BODY_DIM, N_CMD, N_SENSE, body_of, felt_of, source_of

N_PIX = 256
CONTEXT = 2  # кадров контекста, после которых ожидание родительской метакогниции полноценно (r_t и r_{t−1})


class _MLP:
    """r_t, r_{t−1} → Δr; Adam. Нужна только нелинейность для ударов и отскоков."""

    def __init__(self, n_in, n_hid, n_out, rng):
        self.p = {
            "W1": rng.normal(0, 1 / np.sqrt(n_in), (n_in, n_hid)),
            "b1": np.zeros(n_hid),
            "W2": rng.normal(0, 0.1 / np.sqrt(n_hid), (n_hid, n_out)),
            "b2": np.zeros(n_out),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def __call__(self, z):
        h = np.tanh(z @ self.p["W1"] + self.p["b1"])
        return h @ self.p["W2"] + self.p["b2"], h

    def sgd(self, z, err_out, h, lr):
        """err_out = dL/dout для пачки; шаг Adam."""
        n = len(z)
        g = {"W2": h.T @ err_out / n, "b2": err_out.mean(0)}
        dh = err_out @ self.p["W2"].T * (1 - h**2)
        g["W1"], g["b1"] = z.T @ dh / n, dh.mean(0)
        self.t += 1
        for k in self.p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh, vh = self.m[k] / (1 - 0.9**self.t), self.v[k] / (1 - 0.999**self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)


class FastMemory:
    """Быстрая эпизодическая память поправок: ключ (контекст) → поправка к кадру.

    Поправка = Σ_i v_i · exp(−|k − k_i|² / 2σ²). Учится дельта-правилом: ошибка
    кадра пишется в ближайший слот (если он ближе θ), иначе заводится новый слот.
    """

    def __init__(self, sigma=0.05, eta=1.0, max_slots=4096):
        self.sigma, self.eta, self.max_slots = sigma, eta, max_slots
        self.clear()

    def clear(self):
        self.K = np.zeros((0, 2 * N_PIX))
        self.V = np.zeros((0, N_PIX))

    def _w(self, k):
        if not len(self.K):
            return np.zeros(0)
        d2 = ((self.K - k) ** 2).sum(1)
        return np.exp(-d2 / (2 * self.sigma**2))

    def __call__(self, k):
        w = self._w(k)
        return w @ self.V if len(w) else np.zeros(N_PIX)

    def learn(self, k, err):
        w = self._w(k)
        if len(w) and w.max() > 0.5:  # знакомый контекст: правим его слот
            self.V[int(w.argmax())] += self.eta * err
        elif len(self.K) < self.max_slots:
            self.K = np.vstack([self.K, k])
            self.V = np.vstack([self.V, self.eta * err])


class Parent:
    def __init__(
        self, seed=0, n_lat=64, n_hid=192, fast_eta=1.0, online_lr=0.0, space_eta=0.05, prior_lam=0.05
    ):
        rng = np.random.default_rng(seed)
        self.space = DiffElement(N_PIX, n_lat, rng, lam=prior_lam, eta=space_eta)
        self.time = _MLP(2 * n_lat + BODY_DIM, n_hid, n_lat + N_SENSE, rng)
        self.where = DiffElement(N_PIX, n_lat, rng, lam=prior_lam, eta=space_eta)
        self.fast = FastMemory(eta=fast_eta)
        self.online_lr = online_lr
        self.r_mean = np.zeros(n_lat)
        self.learning = True
        self.seeking = None  # влечение SEEKING (parent/seeking.py), заводится при рождении
        self.region = 0  # где родительская метакогниция сейчас: регион, в котором SEEKING меряет прогресс
        self.week = 0  # неделя срока от зачатия (gestation.gestate): с NEST_WEEK на ней есть места голов
        self.reset()

    # ---------- предсказание ----------
    def _expect(self, r1, r0, s=None, c=None):
        """[r_t, r_{t−1}, s_t, c_{t+1}] → (r̂_{t+1}, ŝ_{t+1}, z, h)."""
        lead = np.shape(r1)[:-1]
        s = np.zeros((*lead, N_SENSE)) if s is None else s
        c = np.zeros((*lead, N_CMD)) if c is None else c
        z = np.concatenate([r1, r0, s, c], -1)
        d, h = self.time(z)
        n = np.shape(r1)[-1]
        return r1 + d[..., :n], d[..., n:], z, h

    def expectation(self, command=None):
        """Что родительская метакогниция ожидает прямо сейчас, по прожитому контексту: (r̂_{t+1}, скрытый слой h).
        command — копия команды, которая будет выдана перед следующим кадром."""
        r0 = self.rs[-2] if len(self.rs) > 1 else self.rs[-1]
        r_hat, _, _, h = self._expect(self.rs[-1], r0, self.ss[-1], command)
        return r_hat, h

    def _key(self):
        k = np.concatenate([self.hist[-1], self.hist[-2] if len(self.hist) > 1 else self.hist[-1]])
        return k / (np.linalg.norm(k) + 1e-8)

    def predict(self, command=None):
        """(ожидаемый следующий кадр, ожидаемое состояние r̂). command — копия команды."""
        return self._predict(command)[:2]

    def expect_body(self, command=None):
        """Какой телесный вход s_{t+1} (dx, dy, опора, сердце) родительская метакогниция ждёт на следующем кадре.
        Нули, пока контекста нет."""
        s_hat = self._predict(command)[2]
        return np.zeros(N_SENSE) if s_hat is None else s_hat

    def _predict(self, command=None):
        if not self.rs:  # контекста нет: ожидаем «средний» кадр утробы
            return self.space.expect(self.r_mean), self.r_mean, None
        r0 = self.rs[-2] if len(self.rs) > 1 else self.rs[-1]
        r_hat, s_hat, _, _ = self._expect(self.rs[-1], r0, self.ss[-1], command)
        return self.space.expect(r_hat) + self.fast(self._key()), r_hat, s_hat

    # ---------- протокол предсказателя ----------
    def reset(self):
        self.hist, self.rs, self.ss, self.body_errs, self.values, self.felts = [], [], [], [], [], []

    # ---------- взгляд без обучения ----------
    def fingerprint(self):
        """Отпечаток всех медленных весов: один способ проверить, что их никто не тронул."""
        h = hashlib.sha256()
        for a in (self.space.W, self.where.W, *self.time.p.values(), self.r_mean):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()

    @contextmanager
    def frozen(self, slow=False):
        """Родительская метакогниция только смотрит: ничего не учит, контекст сброшен до и после.
        slow=True — без быстрой памяти, только медленное ожидание (то, что закреплено).
        Это единственный путь пройти клип, не меняя родительскую метакогницию."""
        was, saved = self.learning, (self.fast.K, self.fast.V)
        seeking, region = copy.deepcopy(self.seeking), self.region
        self.learning = False
        if slow:
            self.fast.clear()
        self.reset()
        try:
            yield self
        finally:
            self.fast.K, self.fast.V = saved
            self.seeking, self.region = seeking, region
            self.learning = was
            self.reset()

    def errors(self, clip, slow=False):
        """Ошибка ожидания на каждом кадре клипа (телесный вход берётся из clip.body)."""
        with self.frozen(slow):
            self.region = source_of(clip)
            return np.array([self.step(*x) for x in zip(clip, body_of(clip), felt_of(clip), strict=True)])

    def tau(self, clips, slow=False):
        """τ — медиана ошибки ожидания на кадрах с полным контекстом (t ≥ CONTEXT).

        Одно определение для всех: головы, SEEKING и сна. Отличается только набор клипов,
        на котором τ меряют: для головы и SEEKING — отложенная утроба, для сна — мир дня."""
        return float(np.median(np.concatenate([self.errors(c, slow)[CONTEXT:] for c in clips])))

    def step(self, frame, body=None, felt=None):
        """Кадр x_t, телесный вход body_t = [c_t, s_t] (или None: канала нет) и что
        почувствовал спинной мозг на этом кадре (FELT, или None: петли не было)."""
        x = np.asarray(frame, float).ravel()
        b = np.zeros(BODY_DIM) if body is None else np.asarray(body, float)
        self.felts.append(np.zeros(len(FELT)) if felt is None else np.asarray(felt, float))
        c, s = b[:N_CMD], b[N_CMD:]
        x_hat, r_hat, s_hat = self._predict(c)
        err = float(np.mean((x - x_hat) ** 2))
        if s_hat is not None:
            self.body_errs.append(float(np.mean((s - s_hat) ** 2)))
        if self.learning and self.rs:
            self.fast.learn(self._key(), x - x_hat)
            r_true, _ = self.space.infer(x)
            if self.online_lr > 0:
                r0 = self.rs[-2] if len(self.rs) > 1 else self.rs[-1]
                pr, ps, z, h = self._expect(self.rs[-1], r0, self.ss[-1], c)
                g = np.concatenate([pr - r_true, ps - s])
                self.time.sgd(z[None], g[None], h[None], self.online_lr)
        if self.seeking is not None and len(self.rs) >= CONTEXT:  # ценность кадра (§13)
            self.values.append(self.seeking.observe(err, self.region, self.felts[-1][FELT.index("valence")]))
        r, _ = self.space.infer(x, prior=r_hat)
        self.hist.append(x)
        self.rs.append(r)
        self.ss.append(s)
        return err

    # ---------- утроба ----------
    def fit(self, clips, space_epochs=30, time_epochs=60, batch=256, lr=2e-3, seed=0, log=None):
        """Жизнь в утробе: сначала элемент различения учится хеббово на кадрах,
        затем временной элемент — ожидать следующее состояние."""
        rng = np.random.default_rng(seed)
        X = np.concatenate([np.asarray(c, float).reshape(len(c), -1) for c in clips])
        for ep in range(space_epochs):
            for i in np.array_split(rng.permutation(len(X)), max(1, len(X) // batch)):
                r, e = self.space.infer(X[i])
                self.space.learn(e, r)
            if log:
                log(f"space ep{ep} recon={np.mean(self.space.infer(X)[1] ** 2):.5f}")
        self.r_mean = self.space.infer(X)[0].mean(0)
        Xw = np.array([where_code(x) for x in X])
        for _ in range(space_epochs):
            for i in np.array_split(rng.permutation(len(Xw)), max(1, len(Xw) // batch)):
                r, e = self.where.infer(Xw[i])
                self.where.learn(e, r)
        Z, Y = self.transitions(clips)
        self.z_mean = Z.mean(0)  # гауссов «образ утробы» для сновидений
        self.z_chol = np.linalg.cholesky(np.cov(Z.T) + 1e-6 * np.eye(Z.shape[1]))
        self.train_time(Z, Y, time_epochs, lr, batch, rng, log)
        self.fast.clear()
        self.reset()
        return self

    def transitions(self, clips):
        """[r_t, r_{t−1}, s_t, c_{t+1}] → [r_{t+1}, s_{t+1}] из клипов: материал
        временного элемента. Телесный вход берётся из clip.body (нет — нули)."""
        Z, Y = [], []
        for c in clips:
            B = body_of(c).astype(float)
            C, S = B[:, :N_CMD], B[:, N_CMD:]
            R, _ = self.space.infer(np.asarray(c, float).reshape(len(c), -1))
            for t in range(1, len(R) - 1):
                Z.append(np.concatenate([R[t], R[t - 1], S[t], C[t + 1]]))
                Y.append(np.concatenate([R[t + 1], S[t + 1]]))
            Z.append(np.concatenate([R[0], R[0], S[0], C[1]]))
            Y.append(np.concatenate([R[1], S[1]]))
        return np.array(Z), np.array(Y)

    def dream(self, n, steps=4, rng=None):
        """Сновидение: старт из «образа утробы», дальше родительская метакогниция сама ожидает следующее
        состояние по своему же ожиданию. Возвращает пары (Z → Y) того, что она сейчас
        думает о мире, — материал generative replay (Shin et al. 2017), без хранения утробы."""
        rng = np.random.default_rng(0) if rng is None else rng
        n_lat = len(self.r_mean)
        z = self.z_mean + rng.normal(size=(n, len(self.z_mean))) @ self.z_chol.T
        Zs, Ys = [], []
        for _ in range(steps):
            d, _ = self.time(z)
            y = np.concatenate([z[:, :n_lat] + d[:, :n_lat], d[:, n_lat:]], 1)
            Zs.append(z)
            Ys.append(y)
            # следующий шаг: команда та же (лепет идёт вспышками)
            z = np.concatenate([y[:, :n_lat], z[:, :n_lat], y[:, n_lat:], z[:, -N_CMD:]], 1)
        return np.concatenate(Zs), np.concatenate(Ys)

    def train_time(self, Z, Y, epochs, lr=2e-3, batch=256, rng=None, log=None):
        """Учить временной элемент ожидать r_{t+1}; возвращает MSE последней эпохи."""
        rng = np.random.default_rng(0) if rng is None else rng
        n = (Z.shape[1] - BODY_DIM) // 2
        mse = float("nan")
        for ep in range(epochs):
            tot = 0.0
            for i in np.array_split(rng.permutation(len(Z)), max(1, len(Z) // batch)):
                d, h = self.time(Z[i])
                err = np.concatenate([Z[i, :n], np.zeros((len(i), N_SENSE))], 1) + d - Y[i]
                tot += float((err**2).sum())
                self.time.sgd(Z[i], err, h, lr)
            mse = tot / Y.size
            if log:
                log(f"time ep{ep} mse_r={mse:.5f}")
        return mse

    # ---------- протокол кодировщика ----------
    def embed(self, clip, stream="where"):
        """Траектория состояний родительской метакогниции по клипу, каждое состояние нормировано.

        stream="where": поток «где» (по умолчанию; веха 1.2 — сравнение по последствиям);
        stream="what":  пространственный элемент основного потока, после дивизивной
                        нормализации (Carandini & Heeger 2012).
        """
        if stream == "where":
            R = self.where.infer(np.array([where_code(f) for f in clip]))[0]
        else:
            with self.frozen():
                for f, b in zip(clip, body_of(clip), strict=True):
                    self.step(f, b)
                R = np.array(self.rs)
        return (R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)).ravel()
