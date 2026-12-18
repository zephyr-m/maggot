"""
Ствол и отростки — живой прототип v3 на стандартной среде MiniGrid (Farama).

Сосуд: агент ходит по 4 мирам MiniGrid (Empty, DoorKey, LavaGap, SimpleCrossing) и
каждый шаг предсказывает исход своего действия: повернулся, прошёл, упёрся, сгорел в
лаве, дошёл до цели, поднял, открыл дверь, ничего. Видит только сырое окно 7x7.

Жизнь:
  1. Детство: только пустая комната. Ствол учит «физику» (ходьба, стены).
  2. Жизнь: миры идут блоками по кругу, два круга.
  3. Правила поменялись: в DoorKey действия «поднять» и «открыть» поменялись местами.
     Учитель об этом не знает и продолжает учить старому. Потом проверка, не забыто ли остальное.

Авторы-советчики (говорят не каждый шаг):
  Физика — только про стены и лаву, всегда права, вес постоянный.
  Учитель — прав в 90%, но после смены правил в DoorKey учит устаревшему.
  Болтун — прав в половине случаев.
  Спец по лаве — прав в 95% в LavaGap, в остальных мирах в 30%.

Наш агент:
  ствол       — сеть: сырое окно -> вектор ситуации (+ «интуиция» об исходе); учится и после рождения (во сне)
  правила     — запись: (ситуация, действие) -> счётчики исходов (Дирихле), флаги ошибок
  авторы      — доверие Beta на (автор, игра); игру узнаёт сам по сигнатуре эпизода
  диалог      — предсказывает в моменте: сливает своё правило, интуицию ствола и мнения авторов
  подсознание — сон раз в 100 шагов: сбивает устаревшие правила, пересчитывает доверие, доучивает ствол
Соперники: MLP онлайн, MLP + Replay-500 (видят те же окна, действия и советы).
"""
import os
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(os.path.join(RESULTS, "organism"), exist_ok=True)
import numpy as np, torch, torch.nn as nn, gymnasium as gym, minigrid, copy, json, sys, time
from minigrid.core.world_object import Door, Key, Lava, Wall, Goal
torch.set_num_threads(2)

ENVS = ["MiniGrid-Empty-8x8-v0", "MiniGrid-DoorKey-6x6-v0", "MiniGrid-LavaGapS6-v0", "MiniGrid-SimpleCrossingS9N1-v0"]
SHORT = ["Empty", "DoorKey", "LavaGap", "Crossing"]
OUT = ["повернулся", "прошёл", "упёрся", "сгорел", "цель", "поднял", "открыл", "ничего"]
K = len(OUT); ACTS = [0, 1, 2, 3, 5]; A = len(ACTS)
AUTH = ["Физика", "Учитель", "Болтун", "Спец по лаве"]; NA = len(AUTH)
DIN = 7 * 7 * 14

def encode(img):
    o = np.zeros((7, 7, 14), np.float32)
    ii, jj = np.indices((7, 7))
    o[ii, jj, img[:, :, 0]] = 1; o[ii, jj, 11 + np.minimum(img[:, :, 2], 2)] = 1
    return o.ravel()

def outcome(u, act_real, before, r, term):
    if r > 0: return 4
    if term: return 3
    if act_real in (0, 1): return 0
    if act_real == 2: return 1 if tuple(u.agent_pos) != before["pos"] else 2
    if act_real == 3: return 5 if (u.carrying is not None and before["carry"] is None) else 7
    if act_real == 5:
        f = u.grid.get(*before["front_pos"])
        if isinstance(f, Door) and (f.is_open, f.is_locked) != before["door"]: return 6
        return 7
    return 7

def snapshot(u):
    fp = tuple(u.front_pos); f = u.grid.get(*fp)
    return {"pos": tuple(u.agent_pos), "carry": u.carrying, "front_pos": fp, "front": f,
            "door": (f.is_open, f.is_locked) if isinstance(f, Door) else None}

# ---------------- поток жизни (одинаковый для всех агентов) ----------------
def life(seed, schedule, test=False):
    rng = np.random.default_rng(seed)
    envs = [gym.make(n) for n in ENVS]
    rows = []
    for env_i, steps, swap in schedule:
        swapped = bool(swap)
        env = envs[env_i]; obs, _ = env.reset(seed=int(rng.integers(1e9))); u = env.unwrapped; t_ep = 0
        for _ in range(steps):
            b = snapshot(u)
            if rng.random() < .5 and isinstance(b["front"], Key): a = 3
            elif rng.random() < .5 and isinstance(b["front"], Door): a = 5
            else: a = int(rng.choice([0, 1, 2, 2, 3, 5]))
            real = swap.get(a, a) if swapped else a
            old = None
            if swapped and a in swap:                       # что было бы по старым правилам
                uc = copy.deepcopy(u); bc = snapshot(uc)
                _, r0, te0, _, _ = uc.step(a); old = outcome(uc, a, bc, r0, te0)
            x = encode(obs["image"])
            obs, r, term, trunc, _ = env.step(real); y = outcome(u, real, b, r, term)
            # советы авторов
            claims = np.full(NA, -1)
            fr = b["front"]
            if a == 2 and (isinstance(fr, (Wall, Lava)) or (isinstance(fr, Door) and not fr.is_open)):
                claims[0] = y                                  # физика говорит только о стенах и лаве
            rel = [None, .9, .5, .95 if env_i == 2 else .3]
            for i in (1, 2, 3):
                if rng.random() < .7:
                    truth = old if (i == 1 and old is not None) else y
                    claims[i] = truth if rng.random() < rel[i] else int(rng.choice([k for k in range(K) if k != truth]))
            rows.append((x, ACTS.index(a), y, claims, env_i, (old is not None and old != y), t_ep == 0))
            t_ep += 1
            if term or trunc or t_ep >= 100:
                obs, _ = env.reset(seed=int(rng.integers(1e9))); u = env.unwrapped; t_ep = 0
    return rows

# ---------------- ствол ----------------
class Trunk(nn.Module):
    def __init__(s):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(DIN, 128), nn.ReLU(), nn.Linear(128, 32))
        s.head = nn.Linear(32 + A, K)
    def feat(s, x): return s.enc(x)
    def forward(s, x, a): return s.head(torch.cat([torch.relu(s.enc(x)), nn.functional.one_hot(a, A).float()], 1))

class Organism:
    def __init__(s, seed, authors=True, sleep=True, cap=500, sleep_every=100, per_rule=True):
        torch.manual_seed(seed); s.rng = np.random.default_rng(seed)
        s.tr = Trunk(); s.opt = torch.optim.Adam(s.tr.parameters(), 1e-3)
        s.authors, s.sleep, s.cap, s.every, s.per_rule = authors, sleep, cap, sleep_every, per_rule
        s.keys = None; s.ex = []; s.cnt = None; s.flag = None; s.seen = None
        s.tau = None; s.buf = []; s.nbuf = 0; s.t = 0
        s.games = []; s.game = None; s.ep_sig = None; s.ep_n = 0
        s.trust = {}; s.tlog = []; s.alpha = 1.0; s.ep_cnt = None; s.ep_game = None
        s.born = False; s.eg_cnt = {}
    # --- выбор игры: бесконечная смесь (процесс китайского ресторана, DP-mixture) ---
    # у каждой игры своя модель «какие объекты тут бывают» (Дирихле-мультиномиальная).
    # Эпизод копит улики; через 10 шагов выбирается игра с наибольшей апостериорной
    # вероятностью, или заводится новая, если ни одна не объясняет увиденное.
    # Порога расстояния нет, есть только концентрация alpha.
    def see_game(s, x, new_ep):
        h = x.reshape(7, 7, 14)[:, :, :11].sum((0, 1)); h = 20 * h / h.sum()
        if new_ep or s.ep_cnt is None: s.ep_cnt = h.copy(); s.ep_n = 1; s.ep_game = None
        else: s.ep_cnt += h; s.ep_n += 1
        if s.ep_game is not None:
            s.games[s.ep_game] += h; s.game = s.ep_game; return s.game
        if s.ep_n < 10 and s.games:
            s.game = s.game if s.game is not None else 0; return s.game
        from scipy.special import gammaln
        def dm(c, prior):                                       # log Дирихле-мультиномиального правдоподобия
            return gammaln(prior.sum()) - gammaln(prior.sum() + c.sum()) + (gammaln(prior + c) - gammaln(prior)).sum()
        n_eps = [max(g.sum(), 1) for g in s.games]; N = sum(n_eps)
        base = np.full(11, .1)
        scores = [np.log(n / (N + s.alpha)) + dm(s.ep_cnt, g + base) for g, n in zip(s.games, n_eps)]
        scores.append(np.log(s.alpha * 50 / (N + s.alpha)) + dm(s.ep_cnt, base))
        best = int(np.argmax(scores))
        if best == len(s.games): s.games.append(np.zeros(11))
        s.games[best] += s.ep_cnt; s.ep_game = best; s.game = best; return best
    def merge_games(s): pass
    def T(s, *kk): return s.trust.setdefault(kk, [0., 0.])
    def tval(s, i, g, a=None):
        # иерархия Бета: общее доверие к автору -> в этой игре -> в этом правиле.
        # Мало улик на нижнем уровне — опираемся на верхний (иерархический Байес).
        if i == 0: return .999
        m = .5
        for kk in ((i,), (i, g), (i, g, a)):
            if kk[-1] is None or (len(kk) == 3 and not s.per_rule): break
            ok, bad = s.T(*kk); m = (ok + 4 * m) / (ok + bad + 4)
        return m
    # --- ситуации ---
    @torch.no_grad()
    def key(s, x):
        f = s.tr.feat(torch.tensor(x)[None])[0]; return (f / (f.norm() + 1e-8)).numpy()
    def find(s, k, create):
        if s.keys is not None and len(s.keys):
            d = np.linalg.norm(s.keys - k, axis=1); j = int(d.argmin())
            if d[j] < s.tau or not create or len(s.keys) >= s.cap: return j
        if not create: return None
        s.keys = k[None].copy() if s.keys is None else np.vstack([s.keys, k])
        z = np.zeros((1, A, K))
        s.cnt = z.copy() if s.cnt is None else np.vstack([s.cnt, z])
        s.flag = np.zeros((1, A)) if s.flag is None else np.vstack([s.flag, np.zeros((1, A))])
        s.seen = np.zeros((1, A)) if s.seen is None else np.vstack([s.seen, np.zeros((1, A))])
        return len(s.keys) - 1
    # --- диалог: предсказание в моменте ---
    @torch.no_grad()
    def predict(s, x, a, claims, new_ep, learn=True):
        g = s.see_game(x, new_ep)
        intu = torch.softmax(s.tr(torch.tensor(x)[None], torch.tensor([a])), 1)[0].numpy()
        k = s.key(x); j = s.find(k, create=False)
        own = intu.copy()
        if j is not None and s.born:
            c = s.cnt[j, a]; own = (c + 2 * intu) / (c.sum() + 2)
        logp = np.log(own + 1e-6)
        if s.authors:
            for i in range(NA):
                if claims[i] < 0: continue
                t = s.tval(i, g, a); d = np.full(K, (1 - t) / (K - 1)); d[claims[i]] = t
                logp += np.log(d)
        p = np.exp(logp - logp.max()); return p / p.sum(), g, k
    # --- опыт ---
    def learn(s, x, a, y, claims, g, k, p):
        s.t += 1
        s.nbuf += 1                                             # резервуар 500 сырых окон для сна
        if len(s.buf) < 500: s.buf.append((x, a, y))
        elif s.rng.random() < 500 / s.nbuf: s.buf[s.rng.integers(500)] = (x, a, y)
        if not s.born: return
        j = s.find(k, create=True)
        if len(s.ex) < len(s.keys): s.ex.append(x)
        if p.argmax() != y: s.flag[j, a] += 1                   # «возможно, я ошиблась»
        s.seen[j, a] += 1; s.cnt[j, a, y] += 1
        for i in range(1, NA):
            if claims[i] >= 0: s.tlog.append((i, g, a, claims[i] == y))
        if s.t % s.every == 0: s.dream()
    def dream(s):
        if not s.sleep:
            for i, g, a, ok in s.tlog:                          # без сна доверие копится, но не пересматривается
                for kk in ((i,), (i, g), (i, g, a)):
                    tt = s.T(*kk); tt[0] += ok; tt[1] += 1 - ok
            s.tlog = []; return
        s.merge_games()
        # 1. устаревшие правила
        rate = s.flag / np.maximum(s.seen, 1); st = (s.flag >= 3) & (rate > .4)
        s.cnt[st] *= .05; s.flag[:] = 0; s.seen[:] = 0
        # 2. доверие авторам пачкой, с проверкой «автор изменился»
        from collections import defaultdict
        B = defaultdict(list)
        for i, g, a, ok in s.tlog:
            B[(i,)].append(ok); B[(i, g)].append(ok)
            if s.per_rule: B[(i, g, a)].append(ok)
        for kk, oks in B.items():
            tt = s.T(*kk); m = (tt[0] + 1) / (sum(tt) + 2)
            if len(oks) >= 3 and abs(np.mean(oks) - m) > .3: tt[0] *= .05; tt[1] *= .05   # автор изменился
            tt[0] += sum(oks); tt[1] += len(oks) - sum(oks)
        s.tlog = []
        # 3. ствол доучивается на резервуаре и ключи пересчитываются
        s.train_trunk(30)
        with torch.no_grad():
            F = s.tr.feat(torch.tensor(np.array(s.ex)))
            s.keys = (F / (F.norm(dim=1, keepdim=True) + 1e-8)).numpy()
    def train_trunk(s, iters):
        for _ in range(iters):
            idx = s.rng.integers(len(s.buf), size=64)
            X = torch.tensor(np.array([s.buf[i][0] for i in idx])); Aa = torch.tensor([s.buf[i][1] for i in idx]); Y = torch.tensor([s.buf[i][2] for i in idx])
            s.opt.zero_grad(); nn.functional.cross_entropy(s.tr(X, Aa), Y).backward(); s.opt.step()
    def birth(s):
        s.train_trunk(400)                                      # конец детства
        with torch.no_grad():
            F = s.tr.feat(torch.tensor(np.array([b[0] for b in s.buf])))
            F = (F / (F.norm(dim=1, keepdim=True) + 1e-8)).numpy()
        D = np.linalg.norm(F[:300, None] - F[None, :300], axis=2); np.fill_diagonal(D, 1e9)
        s.tau = max(np.median(D.min(1)) * 3, 1e-3); s.born = True

class Baseline:
    def __init__(s, seed, replay):
        torch.manual_seed(seed); s.rng = np.random.default_rng(seed)
        s.net = nn.Sequential(nn.Linear(DIN + A + NA * (K + 1), 128), nn.ReLU(), nn.Linear(128, K))
        s.opt = torch.optim.Adam(s.net.parameters(), 1e-3); s.replay = replay; s.buf = []; s.n = 0
    def inp(s, x, a, claims):
        c = np.zeros((NA, K + 1), np.float32); c[np.arange(NA), np.where(claims < 0, K, claims)] = 1
        return np.concatenate([x, np.eye(A, dtype=np.float32)[a], c.ravel()])
    @torch.no_grad()
    def predict(s, x, a, claims, new_ep, learn=True):
        return torch.softmax(s.net(torch.tensor(s.inp(x, a, claims))[None]), 1)[0].numpy(), None, None
    def learn(s, x, a, y, claims, *_):
        z = s.inp(x, a, claims); batch = [(z, y)]
        if s.replay:
            s.n += 1
            if len(s.buf) < 500: s.buf.append((z, y))
            elif s.rng.random() < 500 / s.n: s.buf[s.rng.integers(500)] = (z, y)
            batch += [s.buf[i] for i in s.rng.integers(len(s.buf), size=min(31, len(s.buf)))]
        X = torch.tensor(np.array([b[0] for b in batch])); Y = torch.tensor([b[1] for b in batch])
        s.opt.zero_grad(); nn.functional.cross_entropy(s.net(X), Y).backward(); s.opt.step()

def ece(P, Y):
    P = np.array(P); Y = np.array(Y); conf = P.max(1); hit = P.argmax(1) == Y; e = 0
    for lo in np.linspace(0, 1, 11)[:-1]:
        m = (conf >= lo) & (conf < lo + .1 + 1e-9)
        if m.any(): e += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return e

CHILD = [(0, 1500, {})]
LIFE = [(e, 800, {}) for _ in range(2) for e in (1, 2, 3, 0)]
PK, FP = {3: 5, 5: 3}, {2: 3, 3: 2}      # DoorKey: поднять<->открыть; Crossing: вперёд<->поднять
CHANGE = [(1, 400, PK), (3, 400, FP), (2, 400, {}), (1, 400, {}), (3, 400, {}), (1, 400, PK), (3, 400, FP), (0, 400, {})]
TEST = [(0, 400, {}), (1, 400, PK), (2, 400, {}), (3, 400, FP)]

def run(seed):
    stream = life(seed, CHILD + LIFE + CHANGE)
    test = life(1000 + seed, TEST)
    n_child = CHILD[0][1]
    agents = {"Организм (наш)": Organism(seed), "Организм: доверие по игре (как в спеке)": Organism(seed, per_rule=False), "Организм без авторов": Organism(seed, authors=False),
              "Организм без сна": Organism(seed, sleep=False),
              "MLP онлайн": Baseline(seed, False), "MLP + Replay-500": Baseline(seed, True)}
    L = {k: {"hit": [], "P": [], "Y": []} for k in agents}
    for t, (x, a, y, cl, e, sw, ne) in enumerate(stream):
        for k, ag in agents.items():
            if isinstance(ag, Organism) and t == n_child: ag.birth()
            p, g, key = ag.predict(x, a, cl, ne)
            if isinstance(ag, Organism) and t >= n_child: ag.eg_cnt[(e, g)] = ag.eg_cnt.get((e, g), 0) + 1
            L[k]["hit"].append(p.argmax() == y); L[k]["P"].append(p); L[k]["Y"].append(y)
            ag.learn(x, a, y, cl, g, key, p)
    R = {}
    for ag in agents.values():
        if isinstance(ag, Organism):
            ag.env_game = {e: max((n, g) for (ee, g), n in ag.eg_cnt.items() if ee == e)[1] for e in range(4)}
            ag.purity = sum(max(n for (ee, g), n in ag.eg_cnt.items() if ee == e) for e in range(4)) / sum(ag.eg_cnt.values())
    for k, ag in agents.items():
        P = []; Y = []; E = []
        for (x, a, y, cl, e, sw, ne) in test:
            p, *_ = ag.predict(x, a, cl, ne); P.append(p); Y.append(y); E.append(e)
        P, Y, E = np.array(P), np.array(Y), np.array(E); hit = P.argmax(1) == Y
        # адаптация: события «поднять/открыть» в DoorKey после смены правил
        idx = [t for t, r in enumerate(stream) if r[5]]   # только события, где старое правило теперь неверно
        ad = np.array(L[k]["hit"])[idx]
        sw = np.array([t for t, r in enumerate(stream) if r[5]])
        lava = Y == 3
        R[k] = {"тест: точность по всем мирам": hit.mean(),
                **{f"тест: {SHORT[e]}": hit[E == e].mean() for e in range(4)},
                "тест: «сгорит в лаве» угадано": hit[lava].mean() if lava.any() else np.nan,
                "смена правил: первые 10 затронутых событий": ad[:10].mean(),
                "смена правил: последние 10": ad[-10:].mean(),
                "смена правил: затронутых событий всего": len(ad),
                "смена правил: точность по всем затронутым": ad.mean(),
                "онлайн-точность за всю жизнь": np.mean(L[k]["hit"][n_child:]),
                "ECE": ece(L[k]["P"][n_child:], L[k]["Y"][n_child:]),
                "_curve": np.array(L[k]["hit"], float), "_adapt": ad}
        if isinstance(ag, Organism):
            R[k]["ситуаций в памяти"] = len(ag.keys); R[k]["игр узнано"] = len(ag.games); R[k]["чистота узнавания игр"] = ag.purity
            R[k]["_trust"] = {" / ".join([AUTH[kk[0]]] + ([f"игра {kk[1]}"] if len(kk) > 1 else []) + ([f"действие {kk[2]}"] if len(kk) > 2 else [])): round((v[0] + 1) / (sum(v) + 2), 2) for kk, v in sorted(ag.trust.items(), key=str)}
            R[k]["_teacher_now"] = {SHORT[e]: [round(ag.tval(1, g, a), 2) for a in range(A)] for e, g in ag.env_game.items()}
    return R, stream

if __name__ == "__main__":
    seeds = [int(a) for a in sys.argv[1:]] or [0, 1, 2]
    ALL = {}
    for sd in seeds:
        t0 = time.time(); R, stream = run(sd); ALL[sd] = R
        print(f"seed {sd} done {time.time()-t0:.0f}s", flush=True)
        for k, v in R.items(): print(" ", k, {a: (round(float(b), 3) if not isinstance(b, (dict, list, np.ndarray)) else "") for a, b in v.items() if not a.startswith("_")}, flush=True)
        print("  учитель сейчас (по действиям влево,вправо,вперёд,поднять,открыть):", R["Организм (наш)"]["_teacher_now"], flush=True)
    np.save(os.path.join(RESULTS, "organism", "all.npy"), ALL, allow_pickle=True)
    np.save(os.path.join(RESULTS, "organism", "stream_meta.npy"), np.array([(r[4], r[5]) for r in stream]), allow_pickle=True)
