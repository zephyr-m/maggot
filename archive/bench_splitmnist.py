"""
Ствол и отростки на стандартном бенчмарке непрерывного обучения:
Split-MNIST, class-incremental (5 этапов по 2 цифры, номер этапа при тесте НЕ даётся).
Соперники: готовые стратегии из Avalanche (ContinualAI):
  Naive, EWC, SI, LwF, Replay(500), Cumulative (верхняя граница, видит всё сразу).
Плюс прототипные методы на том же замороженном стволе: NCM, SLDA (Hayes & Kanan 2020).
Наш метод: ствол учится только на 1-м этапе и замораживается («до почкования»),
дальше всё новое идёт в явную память ситуаций: прототип -> счётчики классов (Дирихле),
новая ситуация заводится, если пример далёк от всех (порог считается автоматически по 1-му этапу).
"""
import os
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
import torch, torch.nn as nn, numpy as np, json, time, sys
from torch.utils.data import DataLoader
from avalanche.benchmarks.classic import SplitMNIST
from avalanche.models import SimpleMLP
from avalanche.training.supervised import Naive, EWC, SynapticIntelligence, LwF, Replay, Cumulative
from avalanche.training.plugins import EvaluationPlugin
torch.set_num_threads(2)
SEEDS = [0, 1, 2]; EPOCHS = 2; BS = 128; LR = 1e-3

def quiet(): return EvaluationPlugin(loggers=[])

def test_acc(predict, bm):
    out = []
    for exp in bm.test_stream:
        hit = n = 0
        for x, y, *_ in DataLoader(exp.dataset, batch_size=1000):
            hit += (predict(x) == y).sum().item(); n += len(y)
        out.append(hit / n)
    return out  # точность по каждому этапу (по его 2 цифрам)

def run_avalanche(name, bm, seed):
    torch.manual_seed(seed)
    model = SimpleMLP(num_classes=10, hidden_size=400, hidden_layers=2, drop_rate=0)
    opt = torch.optim.Adam(model.parameters(), lr=LR); ce = nn.CrossEntropyLoss()
    kw = dict(train_mb_size=BS, train_epochs=EPOCHS, eval_mb_size=1000, evaluator=quiet())
    S = {"Naive": lambda: Naive(model=model, optimizer=opt, criterion=ce, **kw),
         "EWC": lambda: EWC(model=model, optimizer=opt, criterion=ce, ewc_lambda=5000, **kw),
         "SI": lambda: SynapticIntelligence(model=model, optimizer=opt, criterion=ce, si_lambda=1.0, **kw),
         "LwF": lambda: LwF(model=model, optimizer=opt, criterion=ce, alpha=1.0, temperature=2.0, **kw),
         "Replay-500": lambda: Replay(model=model, optimizer=opt, criterion=ce, mem_size=500, **kw),
         "Cumulative (верхняя граница)": lambda: Cumulative(model=model, optimizer=opt, criterion=ce, **kw)}[name]()
    for exp in bm.train_stream: S.train(exp)
    model.eval()
    with torch.no_grad():
        return test_acc(lambda x: model(x.view(len(x), -1)).argmax(1), bm)

# ---------- ствол: учится только на 1-м этапе, потом заморожен ----------
def train_trunk(bm, seed):
    torch.manual_seed(seed)
    m = SimpleMLP(num_classes=10, hidden_size=400, hidden_layers=2, drop_rate=0)
    opt = torch.optim.Adam(m.parameters(), lr=LR); ce = nn.CrossEntropyLoss()
    exp0 = bm.train_stream[0]
    for _ in range(EPOCHS):
        for x, y, *_ in DataLoader(exp0.dataset, batch_size=BS, shuffle=True):
            opt.zero_grad(); ce(m(x.view(len(x), -1)), y).backward(); opt.step()
    m.eval()
    feat = lambda x: m.features(x.view(len(x), -1))
    return feat

@torch.no_grad()
def collect(feat, ds):
    F, Y = [], []
    for x, y, *_ in DataLoader(ds, batch_size=1000):
        f = feat(x); F.append(f / (f.norm(dim=1, keepdim=True) + 1e-8)); Y.append(y)
    return torch.cat(F), torch.cat(Y)

class SituationMemory:
    """Явная память ситуаций: прототипы + счётчики классов. Порог новой ситуации считается сам."""
    def __init__(s, tau): s.tau = tau; s.K = None; s.cnt = None; s.n = None
    def fit_stream(s, F, Y):
        for f, y in zip(F, Y):
            if s.K is None:
                s.K = f[None].clone(); s.cnt = torch.zeros(1, 10); s.n = torch.zeros(1)
                s.cnt[0, y] += 1; s.n[0] += 1; continue
            d = (s.K - f).norm(dim=1); j = d.argmin()
            # та же ситуация, если близко и не противоречит уже выученному правилу
            if d[j] < s.tau and s.cnt[j].argmax() == y:
                s.n[j] += 1; s.K[j] += (f - s.K[j]) / s.n[j]; s.cnt[j, y] += 1
            else:                                            # новая ситуация
                s.K = torch.cat([s.K, f[None]]); s.cnt = torch.cat([s.cnt, torch.zeros(1, 10)])
                s.cnt[-1, y] += 1; s.n = torch.cat([s.n, torch.ones(1)])
    def predict(s, F, k=5):
        d = torch.cdist(F, s.K); dk, ik = d.topk(k, largest=False)
        w = torch.exp(-(dk / s.tau) ** 2)[..., None]
        P = (w * (s.cnt[ik] + .1) / (s.cnt[ik].sum(-1, keepdim=True) + 1)).sum(1)
        return P.argmax(1)

def run_trunk_methods(bm, seed):
    feat = train_trunk(bm, seed)
    F0, _ = collect(feat, bm.train_stream[0].dataset)
    idx = torch.randperm(len(F0))[:2000]; D = torch.cdist(F0[idx], F0[idx]); D.fill_diagonal_(1e9)
    tau = D.min(1).values.median().item() * 3          # порог: автоматически по 1-му этапу
    mem = SituationMemory(tau)
    mean = torch.zeros(10, F0.shape[1]); cnum = torch.zeros(10)
    cov = torch.zeros(F0.shape[1], F0.shape[1]); tot = 0; mu_all = torch.zeros(F0.shape[1])
    for exp in bm.train_stream:
        F, Y = collect(feat, exp.dataset)
        g = torch.Generator().manual_seed(seed); perm = torch.randperm(len(F), generator=g)
        F, Y = F[perm], Y[perm]
        mem.fit_stream(F, Y)
        for c in Y.unique():                                 # NCM / SLDA: потоковые средние и ковариация
            fc = F[Y == c]; mean[c] = (mean[c] * cnum[c] + fc.sum(0)) / (cnum[c] + len(fc)); cnum[c] += len(fc)
        for f in F:  # потоковая ковариация (Welford)
            tot += 1; d1 = f - mu_all; mu_all += d1 / tot; cov += torch.outer(d1, f - mu_all)
    Sigma = cov / tot; Lam = torch.linalg.inv((1 - 1e-4) * Sigma + 1e-4 * torch.eye(len(Sigma)))
    W = mean @ Lam; b = -0.5 * (W * mean).sum(1)
    ncm = lambda x: torch.cdist(collect_x(feat, x), mean).argmin(1)
    slda = lambda x: (collect_x(feat, x) @ W.T + b).argmax(1)
    ours = lambda x: mem.predict(collect_x(feat, x))
    with torch.no_grad():
        return {"Ствол + память ситуаций (наш)": test_acc(ours, bm),
                "NCM на том же стволе": test_acc(ncm, bm),
                "SLDA на том же стволе": test_acc(slda, bm)}, len(mem.K)

def collect_x(feat, x):
    f = feat(x); return f / (f.norm(dim=1, keepdim=True) + 1e-8)

RES = {}; PROTOS = []
for seed in SEEDS:
    bm = SplitMNIST(n_experiences=5, seed=seed, return_task_id=False)
    t = time.time()
    for name in ["Naive", "EWC", "SI", "LwF", "Replay-500", "Cumulative (верхняя граница)"]:
        RES.setdefault(name, []).append(run_avalanche(name, bm, seed))
        print(seed, name, np.mean(RES[name][-1]).round(3), f"{time.time()-t:.0f}s", flush=True)
    r, npro = run_trunk_methods(bm, seed); PROTOS.append(npro)
    for k, v in r.items():
        RES.setdefault(k, []).append(v); print(seed, k, np.mean(v).round(3), flush=True)

S = {}
for k, v in RES.items():
    a = np.array(v)                                         # seeds × этапы
    S[k] = {"средняя точность по всем 10 цифрам": f"{a.mean(1).mean()*100:.1f} ± {a.mean(1).std()*100:.1f}",
            "точность по этапам 1..5": (a.mean(0) * 100).round(1).tolist()}
S["_прототипов у нашей памяти"] = float(np.mean(PROTOS))
json.dump(S, open(os.path.join(RESULTS, "v3_splitmnist_results.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(S, ensure_ascii=False, indent=1))
