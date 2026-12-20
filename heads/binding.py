"""Связка граней (ZEP-22, питч рождения Г4, Г8): навык сознания после рождения, не четвёртая голова.

Сознание ведёт фокус (consciousness.py); после рождения в фокус приходят три грани одного
такта: картинка, звук, форма (worlds.postnatal.world.Scene). Связать грани в одно событие —
дело того, кто держит фокус (Treisman & Gelade 1980). Первое, что связывает младенец, — не «что
это», а «когда»: звук удара приходит в тот же миг, что резкая смена вида (амодальная
синхронность, Bahrick 1988; Lewkowicz 2010).

Как: для каждой грани своё ожидание «сейчас будет звук» по резкости смены грани (|Δ²| по
кадрам: у картинки — латенты глаз эталона, у формы — поле SDF). Учится на ходу, без учителя:
ответ приходит сам, по звуку того же такта (NLMS, как быстрый слой сознания). Совпадение граней
сцены — корреляция ожидания с началом звука (или двух ожиданий между собой — перенос:
картинку и форму вместе не учили, связывает их звук).
"""

import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FACETS = ("picture", "shape")
LR = 0.05  # шаг NLMS: прототип на сценах сида 1001 (0,01–0,2 дают то же)


def sharpness(x):
    """Резкость смены грани по кадрам: |Δ²x|, первые два кадра — нули. x: (T, d)."""
    x = np.asarray(x, float).reshape(len(x), -1)
    d2 = np.abs(np.diff(x, 2, axis=0))
    return np.vstack([np.zeros((2, x.shape[1])), d2])


def motion(x):
    """Смена грани со знаком (2.1′, ZEP-83): |Δ²x|, Δ²x и Δx по кадрам. Удар — это не любая резкая
    смена, а разворот движения (падало вниз — пошло вверх); модуль этого не видит. x: (T, d)."""
    x = np.asarray(x, float).reshape(len(x), -1)
    d1 = np.vstack([np.zeros((1, x.shape[1])), np.diff(x, 1, axis=0)])
    d2 = np.vstack([np.zeros((2, x.shape[1])), np.diff(x, 2, axis=0)])
    return np.hstack([np.abs(d2), d2, d1])


def onset(sound):
    """Начало звука по кадрам: рост громкости (сумма полос), спад — ноль. sound: (T, BANDS)."""
    loud = np.asarray(sound, float).sum(1)
    return np.r_[loud[0], np.maximum(np.diff(loud), 0)]


def facets(parent, scene, change=sharpness):
    """Грани сцены для связки: {грань: смена (T, d)}; картинка — через глаза эталона.
    change — sharpness (2.1) или motion (2.1′)."""
    r, _ = parent.space.infer(scene.frames.reshape(len(scene.frames), -1).astype(float))
    return {"picture": change(r), "shape": change(scene.shape)}


def agreement(a, b):
    """Насколько два ряда идут в такт: корреляция; у постоянного ряда — 0."""
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


class Binding:
    """Ожидание звука по каждой грани; dims — {грань: размер признака}."""

    def __init__(self, dims, lr=LR, seed=None):
        rng = None if seed is None else np.random.default_rng(seed)
        self.lr = lr
        # необученная (контроль) — случайные веса того же масштаба; обучение начинается с нуля
        self.w = {
            f: np.zeros(d + 1) if rng is None else rng.standard_normal(d + 1) / np.sqrt(d + 1)
            for f, d in dims.items()
        }

    def expect(self, facet, x):
        """Ожидание «сейчас звук» по кадрам грани."""
        x = np.asarray(x, float)
        return np.c_[x, np.ones(len(x))] @ self.w[facet]

    def learn(self, feats, sound):
        """Такт за тактом: каждая грань учится ждать начало звука того же такта (NLMS)."""
        y = onset(sound)
        for f, x in feats.items():
            w = self.w[f]
            for z, t in zip(np.c_[x, np.ones(len(x))], y, strict=True):
                w += self.lr * (t - z @ w) * z / (z @ z + 1e-6)

    def sync(self, feats, sound, shift):
        """(в такт, сдвинуто на shift кадров) для каждой грани и для переноса картинка↔форма."""
        y = onset(sound)
        e = {f: self.expect(f, x) for f, x in feats.items()}
        out = {f: (agreement(e[f], y), agreement(e[f], np.roll(y, shift))) for f in FACETS}
        out["transfer"] = (
            agreement(e["picture"], e["shape"]),
            agreement(e["picture"], np.roll(e["shape"], shift)),
        )
        return out


# ---------- 2.4 связка «что» (ZEP-87, питч «первые месяцы», Г2) ----------
WHAT_DIM = 6  # общих осей звука и картинки
HIT_FRAMES = 4  # кадров звука от удара и кадров картинки до и после него


class What:
    """Связка «что»: общие оси звука удара и картинки предмета (CCA, канонические корреляции,
    Hotelling 1936; sklearn). Учится на ударах дня: звук и картинка одного удара — пара."""

    def __init__(self, dim=WHAT_DIM):
        self.dim = dim

    def learn(self, sound, picture):
        """sound, picture: (n ударов, d) — признаки звука и картинки одного удара."""
        self.s, self.p = StandardScaler().fit(sound), StandardScaler().fit(picture)
        self.cca = CCA(self.dim, max_iter=2000).fit(self.s.transform(sound), self.p.transform(picture))
        return self

    def match(self, sound, picture):
        """Насколько звук i ждёт картинку j: косинус в общих осях, (n звуков, m картинок)."""
        a, b = self.cca.transform(self.s.transform(sound), self.p.transform(picture))
        a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-12
        b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-12
        return a @ b.T


# ---------- 2.6 тяжёлое бьёт сильнее (ZEP-57, питч «первые месяцы», Г4) ----------
class Loudness:
    """Ожидание громкости удара по виду предмета перед ударом: линейная регрессия с подбором
    регуляризации (RidgeCV, sklearn). Учится на ударах дня: картинка до удара → log громкости."""

    def learn(self, picture, loud):
        """picture: (n, d) — признаки картинки до удара; loud: (n,) — log начала звука."""
        self.model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 20))).fit(
            picture, loud
        )
        return self

    def expect(self, picture):
        return self.model.predict(picture)


# ---------- Первые слова (ZEP-78, питч рождения Г5, веха 2.2 = H4) ----------
# Голова слов связывает фразу мамы с тем, что Опарыш видит в этот миг. Контрастно, как CVCL
# (Vong et al. 2024): вложение фразы (среднее слов) и проекция сцены (зрение 2.3) сближаются у
# настоящей пары и расходятся у чужих пар из недавней памяти (InfoNCE в обе стороны). Учится на
# ходу, фраза за фразой: так в живом режиме видно, как растёт связь слово ↔ предмет.
WORD_DIM = 16  # общее пространство слов и сцен
TAU = 0.2  # температура InfoNCE
WORD_LR = 0.05  # шаг SGD
WORD_STEPS = 3  # шагов на новую пару
MEMORY = 64  # пар в памяти для чужих (негативов)


class Words:
    """Голова слов: learn(слова фразы, признаки сцены) по одной паре; match, choose, expect."""

    def __init__(self, scene_dim, seed=0):
        self.rng = np.random.default_rng(seed)
        self.W = self.rng.normal(0, 1 / np.sqrt(scene_dim), (scene_dim, WORD_DIM))
        self.vocab, self.E, self.memory = {}, np.zeros((0, WORD_DIM)), []
        self.proto = {}  # слово (номер) → [сумма сцен, сколько раз]: прототип сцены слова (ZEP-139)

    def _ids(self, words):
        for w in words:
            if w not in self.vocab:
                self.vocab[w] = len(self.vocab)
                self.E = np.vstack([self.E, self.rng.normal(0, 0.1, WORD_DIM)])
        return [self.vocab[w] for w in words]

    def _say(self, ids):
        return self.E[ids].mean(0)

    def learn(self, words, scene, steps=WORD_STEPS):
        """Одна пара «фраза — сцена»; пустая фраза ничего не учит. steps — шагов (тоска: меньше, ZEP-115)."""
        if not words:
            return self
        ids, scene = self._ids(words), np.asarray(scene, float)
        self.memory = [*self.memory[-(MEMORY - 1) :], (ids, scene)]
        for i in ids:
            total, n = self.proto.get(i, (0.0, 0))
            self.proto[i] = (total + scene, n + 1)
        for _ in range(steps):
            self._step()
        return self

    def replay(self, steps):
        """Ночь (ZEP-120): пары дня из памяти проигрываются ещё steps шагов — как во сне (реактивация
        памяти, Diekelmann & Born 2010). Пустая память — ничего."""
        for _ in range(steps if self.memory else 0):
            self._step()
        return self

    def _step(self):
        ids = [m[0] for m in self.memory]
        X = np.array([m[1] for m in self.memory])
        U, V = np.array([self._say(i) for i in ids]), X @ self.W
        logits = U @ V.T / TAU
        P = np.exp(logits - logits.max(1, keepdims=True))
        Q = np.exp(logits - logits.max(0, keepdims=True))
        G = (P / P.sum(1, keepdims=True) + Q / Q.sum(0, keepdims=True) - 2 * np.eye(len(ids))) / (
            TAU * len(ids)
        )
        gU, gV = G @ V, G.T @ U
        self.W -= WORD_LR * X.T @ gV
        for row, i in zip(gU, ids, strict=True):
            np.subtract.at(self.E, i, WORD_LR * row / len(i))

    def match(self, word, scenes):
        """Сходство слова со сценами (n,); незнакомое слово — нули."""
        if word not in self.vocab:
            return np.zeros(len(scenes))
        return (np.asarray(scenes, float) @ self.W) @ self.E[self.vocab[word]]

    def choose(self, word, scenes):
        """Номер сцены, которую слово называет (выбор референта, H4)."""
        return int(np.argmax(self.match(word, scenes)))

    def expect(self, scene, words, k=3):
        """Какие из words Опарыш ждёт услышать к сцене: [(слово, сходство)] по убыванию, k первых."""
        v = np.asarray(scene, float) @ self.W
        s = [(w, float(self.E[self.vocab[w]] @ v)) for w in words if w in self.vocab]
        return sorted(s, key=lambda p: -p[1])[:k]
