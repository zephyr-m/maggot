"""
Ствол и отростки, v0: минимальная проверка слоя правил и авторов.
Сравнение с обычной сетью (MLP, онлайн-SGD) на игрушечном мире.

Эксп. 1: правила меняются посреди обучения (только в игре 0).
Эксп. 2: три автора с разной надёжностью, в середине надёжный автор начинает врать в игре 2.
Метрики: точность во времени, скорость адаптации, забывание неизменённых правил, калибровка (ECE).
"""
import os
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
import numpy as np, warnings, json
from sklearn.neural_network import MLPClassifier
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

G, C = 3, 4            # игр, цветов
T, FLIP = 3000, 1500   # шагов, момент смены правил
NOISE = 0.05
SEEDS = 10
WIN = 50

def onehot(g, c):
    x = np.zeros(G + C); x[g] = 1; x[G + c] = 1; return x

# ---------- агент: явные правила (Beta) + флаги + «сон» ----------
class RuleAgent:
    def __init__(self, sleep=True, every=50):
        self.a = np.ones((G, C)); self.b = np.ones((G, C))
        self.flags = np.zeros((G, C)); self.seen = np.zeros((G, C))
        self.sleep, self.every, self.t = sleep, every, 0
    def prob(self, g, c): return self.a[g, c] / (self.a[g, c] + self.b[g, c])
    def update(self, g, c, y):
        p = self.prob(g, c)
        if (p > .5) != y: self.flags[g, c] += 1          # быстрый слой: «возможно, я ошиблась»
        self.seen[g, c] += 1
        self.a[g, c] += y; self.b[g, c] += 1 - y
        self.t += 1
        if self.sleep and self.t % self.every == 0:       # медленный слой: пакетный разбор
            rate = self.flags / np.maximum(self.seen, 1)
            stale = (self.flags >= 3) & (rate > .4)
            self.a[stale] = 1 + (self.a[stale] - 1) * .05  # сбить вес устаревшего правила
            self.b[stale] = 1 + (self.b[stale] - 1) * .05
            self.flags[:] = 0; self.seen[:] = 0

def mlp():
    return MLPClassifier(hidden_layer_sizes=(32,), learning_rate_init=0.01, random_state=0)

def mlp_prob(m, x, fitted):
    return m.predict_proba(x[None])[0, 1] if fitted else 0.5

def ece(p, y, bins=10):
    p, y = np.array(p), np.array(y); conf = np.maximum(p, 1 - p); hit = ((p > .5) == y)
    e = 0
    for lo in np.linspace(.5, 1, bins, endpoint=False):
        m = (conf >= lo) & (conf < lo + .5 / bins + (1e-9 if lo + .5/bins >= 1 else 0))
        if m.any(): e += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return e

def recovery(acc, thr=.85):
    post = acc[FLIP:]
    sm = np.convolve(post, np.ones(WIN) / WIN, "valid")
    idx = np.where(sm >= thr)[0]
    return int(idx[0]) if len(idx) else None

# ---------- эксперимент 1 ----------
def exp1(seed):
    rng = np.random.default_rng(seed)
    rules = rng.integers(0, 2, (G, C))
    agents = {"Правила+сон": RuleAgent(True), "Правила без сна": RuleAgent(False)}
    net = mlp(); fitted = False
    log = {k: {"acc": [], "p": [], "y": [], "g": []} for k in [*agents, "MLP"]}
    for t in range(T):
        if t == FLIP: rules[0] = 1 - rules[0]
        g, c = rng.integers(G), rng.integers(C)
        y = rules[g, c] if rng.random() > NOISE else 1 - rules[g, c]
        truth = rules[g, c]
        for k, a in agents.items():
            p = a.prob(g, c); L = log[k]
            L["acc"].append((p > .5) == truth); L["p"].append(p); L["y"].append(y); L["g"].append(g)
            a.update(g, c, y)
        x = onehot(g, c); p = mlp_prob(net, x, fitted); L = log["MLP"]
        L["acc"].append((p > .5) == truth); L["p"].append(p); L["y"].append(y); L["g"].append(g)
        net.partial_fit(x[None], [y], classes=[0, 1]); fitted = True
    return log

# ---------- эксперимент 2 ----------
REL = np.array([[.95, .95, .95],   # A: надёжный
                [.5, .5, .5],      # B: врёт в половине случаев
                [.5, .95, .5]])    # C: прав только в игре 1
class TrustAgent:
    def __init__(self, sleep=True, every=50):
        self.a = np.ones((3, G)); self.b = np.ones((3, G))
        self.err = np.zeros((3, G)); self.n = np.zeros((3, G))
        self.sleep, self.every, self.t = sleep, every, 0
    def trust(self): return self.a / (self.a + self.b)
    def prob(self, g, claims):
        tr = np.clip(self.trust()[:, g], .01, .99)
        lo = np.sum(np.where(claims == 1, 1, -1) * np.log(tr / (1 - tr)))  # слияние мнений с весами авторов
        return 1 / (1 + np.exp(-lo))
    def update(self, g, claims, y):
        ok = (claims == y).astype(float)
        exp_ = self.trust()[:, g]
        self.err[:, g] += (exp_ > .7) & (ok == 0); self.n[:, g] += 1
        self.a[:, g] += ok; self.b[:, g] += 1 - ok
        self.t += 1
        if self.sleep and self.t % self.every == 0:
            rate = self.err / np.maximum(self.n, 1)
            stale = (self.err >= 3) & (rate > .3)
            self.a[stale] = 1 + (self.a[stale] - 1) * .05
            self.b[stale] = 1 + (self.b[stale] - 1) * .05
            self.err[:] = 0; self.n[:] = 0

def exp2(seed):
    rng = np.random.default_rng(100 + seed)
    rules = rng.integers(0, 2, (G, C)); rel = REL.copy()
    agents = {"Авторы+сон": TrustAgent(True), "Авторы без сна": TrustAgent(False)}
    net = mlp(); fitted = False
    log = {k: {"acc": [], "p": [], "y": []} for k in [*agents, "MLP", "Большинство"]}
    trust_hist = []
    for t in range(T):
        if t == FLIP: rel[0, 2] = .05   # надёжный автор A начинает врать в игре 2
        g, c = rng.integers(G), rng.integers(C)
        truth = rules[g, c]
        claims = np.array([truth if rng.random() < rel[i, g] else 1 - truth for i in range(3)])
        for k, a in agents.items():
            p = a.prob(g, claims); L = log[k]
            L["acc"].append((p > .5) == truth); L["p"].append(p); L["y"].append(truth)
            a.update(g, claims, truth)
        maj = claims.mean(); L = log["Большинство"]
        L["acc"].append((maj > .5) == truth); L["p"].append(maj); L["y"].append(truth)
        x = np.concatenate([np.eye(G)[g], claims, np.eye(G)[g].repeat(3) * np.tile(claims, G)])
        p = mlp_prob(net, x, fitted); L = log["MLP"]
        L["acc"].append((p > .5) == truth); L["p"].append(p); L["y"].append(truth)
        net.partial_fit(x[None], [truth], classes=[0, 1]); fitted = True
        trust_hist.append(agents["Авторы+сон"].trust().copy())
    return log, np.array(trust_hist)

# ---------- прогон ----------
R1 = [exp1(s) for s in range(SEEDS)]
R2 = [exp2(s) for s in range(SEEDS)]

def summarize(R, names, extra_unchanged=False):
    out = {}
    for k in names:
        accs = np.array([r[k]["acc"] for r in R], float)
        rec = [recovery(a) for a in accs]
        d = {
            "точность до смены": round(accs[:, FLIP-500:FLIP].mean(), 3),
            "точность 200 шагов после": round(accs[:, FLIP:FLIP+200].mean(), 3),
            "точность в конце": round(accs[:, -500:].mean(), 3),
            "шагов до 85% после смены": (int(np.mean([x for x in rec if x is not None])) if any(x is not None for x in rec) else "не восстановилась"),
            "ECE (калибровка, меньше=лучше)": round(np.mean([ece(r[k]["p"], r[k]["y"]) for r in R]), 3),
        }
        if extra_unchanged:
            un = []
            for r in R:
                g = np.array(r[k]["g"]); a = np.array(r[k]["acc"], float)
                m = (np.arange(T) >= FLIP) & (np.arange(T) < FLIP + 300) & (g != 0)
                un.append(a[m].mean())
            d["неизменённые игры сразу после смены"] = round(np.mean(un), 3)
        out[k] = d
    return out

S1 = summarize(R1, ["Правила+сон", "Правила без сна", "MLP"], True)
S2 = summarize([r[0] for r in R2], ["Авторы+сон", "Авторы без сна", "MLP", "Большинство"])
trust_end = np.mean([r[1][-1] for r in R2], 0)
S2["доверие в конце (авторы×игры), истина после смены: A=[.95,.95,.05] B=.5 C=[.5,.95,.5]"] = np.round(trust_end, 2).tolist()
json.dump({"эксп1_смена_правил": S1, "эксп2_авторы": S2}, open(os.path.join(RESULTS, "v0_results.json"), "w"), ensure_ascii=False, indent=2)
print(json.dumps({"эксп1": S1, "эксп2": S2}, ensure_ascii=False, indent=1))

# ---------- графики ----------
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
def curve(axx, R, names, title):
    for k in names:
        accs = np.array([r[k]["acc"] for r in R], float).mean(0)
        axx.plot(np.convolve(accs, np.ones(WIN)/WIN, "valid"), label=k)
    axx.axvline(FLIP, color="k", ls="--", lw=1); axx.set_ylim(.4, 1.02)
    axx.set_title(title); axx.set_xlabel("шаг"); axx.set_ylabel("точность"); axx.legend(fontsize=8)
curve(ax[0], R1, ["Правила+сон", "Правила без сна", "MLP"], "Эксп.1: правила в игре 0 перевернулись")
curve(ax[1], [r[0] for r in R2], ["Авторы+сон", "Авторы без сна", "MLP", "Большинство"], "Эксп.2: надёжный автор стал врать в игре 2")
th = np.mean([r[1] for r in R2], 0)
for i, n in enumerate("ABC"):
    for g in range(G):
        ax[2].plot(th[:, i, g], label=f"{n}, игра {g}", lw=1.2, ls=["-", "--", ":"][g], color=f"C{i}")
ax[2].axvline(FLIP, color="k", ls="--", lw=1)
ax[2].set_title("Веса доверия к авторам (с «сном»)"); ax[2].set_xlabel("шаг"); ax[2].legend(fontsize=7, ncol=3)
plt.tight_layout(); plt.savefig(os.path.join(RESULTS, "v0_results.png"), dpi=110)
