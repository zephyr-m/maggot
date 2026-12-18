"""Ствол стадии 1: кодировщик + предсказатель следующего кадра из элементов различения.

Устройство (все уровни передают наверх только ошибку):
  * пространственный элемент различения (DiffElement): кадр x_t → состояние r_t,
    ошибка e_t = x_t − W r_t. Это кодировщик ствола.
  * временной элемент: из r_t, r_{t−1} ожидает r̂_{t+1} (малая сеть, 1 скрытый слой).
    Ожидание r̂ служит априорным для вывода следующего r (predictive coding во времени),
    а кадр ожидается как x̂_{t+1} = W r̂_{t+1}.
  * быстрая память (FastMemory): поправки к ожиданию кадра, привязанные к недавнему
    контексту, как быстрые веса (Ba et al. 2016) с гауссовой избирательностью ключа.
    Даёт стимул-специфичное привыкание (SSA): повтор того же стимула ожидается всё
    точнее, а новый стимул поправок не получает. Стирается после утробы.

  * поток «где» (trunk/where.py): латеральное торможение → свой элемент различения.
    Его состояния — это пространство ствола для сравнения клипов по последствиям
    (веха 1.2): куда что сдвинулось, а не как выглядит.

Медленные веса в step по умолчанию не учатся (online_lr=0): днём учится только быстрая
память, медленное — в утробе и во сне (Complementary Learning Systems, McClelland 1995).

Протокол предсказателя (baselines.rivals): reset(), step(frame) -> MSE, learning.
Протокол кодировщика (веха 1.2): embed(clip) -> вектор.
"""

import numpy as np

from trunk.element import DiffElement
from trunk.where import where_code

N_PIX = 256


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


class Trunk:
    def __init__(
        self, seed=0, n_lat=64, n_hid=192, fast_eta=1.0, online_lr=0.0, space_eta=0.05, prior_lam=0.05
    ):
        rng = np.random.default_rng(seed)
        self.space = DiffElement(N_PIX, n_lat, rng, lam=prior_lam, eta=space_eta)
        self.time = _MLP(2 * n_lat, n_hid, n_lat, rng)
        self.where = DiffElement(N_PIX, n_lat, rng, lam=prior_lam, eta=space_eta)
        self.fast = FastMemory(eta=fast_eta)
        self.online_lr = online_lr
        self.r_mean = np.zeros(n_lat)
        self.learning = True
        self.reset()

    # ---------- предсказание ----------
    def _expect_r(self, r1, r0):
        z = np.concatenate([r1, r0], -1)
        d, h = self.time(z)
        return r1 + d, z, h

    def _key(self):
        k = np.concatenate([self.hist[-1], self.hist[-2] if len(self.hist) > 1 else self.hist[-1]])
        return k / (np.linalg.norm(k) + 1e-8)

    def predict(self):
        """(ожидаемый следующий кадр, ожидаемое состояние r̂)."""
        if not self.rs:  # контекста нет: ожидаем «средний» кадр утробы
            return self.space.expect(self.r_mean), self.r_mean
        r0 = self.rs[-2] if len(self.rs) > 1 else self.rs[-1]
        r_hat, _, _ = self._expect_r(self.rs[-1], r0)
        return self.space.expect(r_hat) + self.fast(self._key()), r_hat

    # ---------- протокол предсказателя ----------
    def reset(self):
        self.hist, self.rs = [], []

    def step(self, frame):
        x = np.asarray(frame, float).ravel()
        x_hat, r_hat = self.predict()
        err = float(np.mean((x - x_hat) ** 2))
        if self.learning and self.rs:
            self.fast.learn(self._key(), x - x_hat)
            r_true, _ = self.space.infer(x)
            if self.online_lr > 0:
                r0 = self.rs[-2] if len(self.rs) > 1 else self.rs[-1]
                pred, z, h = self._expect_r(self.rs[-1], r0)
                self.time.sgd(z[None], (pred - r_true)[None], h[None], self.online_lr)
        r, _ = self.space.infer(x, prior=r_hat)
        self.hist.append(x)
        self.rs.append(r)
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
        for ep in range(space_epochs):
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
        """Пары (r_t, r_{t−1}) → r_{t+1} из клипов: материал временного элемента."""
        Z, Y = [], []
        for c in clips:
            R, _ = self.space.infer(np.asarray(c, float).reshape(len(c), -1))
            for t in range(1, len(R) - 1):
                Z.append(np.concatenate([R[t], R[t - 1]]))
                Y.append(R[t + 1])
            Z.append(np.concatenate([R[0], R[0]]))
            Y.append(R[1])
        return np.array(Z), np.array(Y)

    def dream(self, n, steps=4, rng=None):
        """Сновидение: старт из «образа утробы», дальше ствол сам ожидает следующее
        состояние по своему же ожиданию. Возвращает пары (Z → Y) того, что он сейчас
        думает о мире, — материал generative replay (Shin et al. 2017), без хранения утробы."""
        rng = np.random.default_rng(0) if rng is None else rng
        n_lat = len(self.r_mean)
        z = self.z_mean + rng.normal(size=(n, len(self.z_mean))) @ self.z_chol.T
        Zs, Ys = [], []
        for _ in range(steps):
            d, _ = self.time(z)
            y = z[:, :n_lat] + d
            Zs.append(z)
            Ys.append(y)
            z = np.concatenate([y, z[:, :n_lat]], 1)
        return np.concatenate(Zs), np.concatenate(Ys)

    def train_time(self, Z, Y, epochs, lr=2e-3, batch=256, rng=None, log=None):
        """Учить временной элемент ожидать r_{t+1}; возвращает MSE последней эпохи."""
        rng = np.random.default_rng(0) if rng is None else rng
        n = Z.shape[1] // 2
        mse = float("nan")
        for ep in range(epochs):
            tot = 0.0
            for i in np.array_split(rng.permutation(len(Z)), max(1, len(Z) // batch)):
                d, h = self.time(Z[i])
                err = Z[i, :n] + d - Y[i]
                tot += float((err**2).sum())
                self.time.sgd(Z[i], err, h, lr)
            mse = tot / Y.size
            if log:
                log(f"time ep{ep} mse_r={mse:.5f}")
        return mse

    # ---------- протокол кодировщика ----------
    def embed(self, clip, stream="where"):
        """Траектория состояний ствола по клипу, каждое состояние нормировано.

        stream="where": поток «где» (по умолчанию; веха 1.2 — сравнение по последствиям);
        stream="what":  пространственный элемент основного потока, после дивизивной
                        нормализации (Carandini & Heeger 2012).
        """
        if stream == "where":
            R = self.where.infer(np.array([where_code(f) for f in clip]))[0]
        else:
            was, self.learning = self.learning, False
            try:
                self.reset()
                for f in clip:
                    self.step(f)
                R = np.array(self.rs)
            finally:
                self.learning = was
                self.reset()
        return (R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-8)).ravel()
