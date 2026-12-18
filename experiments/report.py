import os
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(os.path.join(RESULTS, "organism"), exist_ok=True)
import numpy as np, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ALL = np.load(os.path.join(RESULTS, "organism", "all.npy"), allow_pickle=True).item()
meta = np.load(os.path.join(RESULTS, "organism", "stream_meta.npy"), allow_pickle=True)
names = list(ALL[0].keys()); seeds = list(ALL)
S = {}
for k in names:
    keys = [a for a in ALL[0][k] if not a.startswith("_")]
    S[k] = {a: f"{np.nanmean([ALL[s][k][a] for s in seeds]):.3f}" for a in keys}
json.dump(S, open(os.path.join(RESULTS, "v4_organism_summary.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(S, ensure_ascii=False, indent=1))
print(json.dumps(ALL[0]["Организм (наш)"]["_trust"], ensure_ascii=False))

fig, ax = plt.subplots(1, 2, figsize=(15, 4.8))
for k in names:
    c = np.mean([ALL[s][k]["_curve"] for s in seeds], 0)
    ax[0].plot(np.convolve(c, np.ones(200) / 200, "valid"), label=k, lw=1.2)
b = 1500
for i, (e, n) in enumerate([(None, 1500)] + [(None, 800)] * 8 + [(None, 1200), (None, 600), (None, 600)]):
    b2 = b
ax[0].axvline(1500, color="k", ls=":", lw=1); ax[0].axvline(1500 + 6400, color="r", ls="--", lw=1)
ax[0].text(200, .33, "детство", fontsize=8); ax[0].text(7950, .33, "правила\nпоменялись", fontsize=8, color="r")
ax[0].set_ylim(.3, 1.005); ax[0].set_title("Точность предсказания исхода за всю жизнь (MiniGrid, 3 сида)")
ax[0].set_xlabel("шаг жизни"); ax[0].legend(fontsize=7)
for k in names:
    ad = [ALL[s][k]["_adapt"] for s in seeds]; m = min(map(len, ad))
    c = np.mean([a[:m] for a in ad], 0)
    ax[1].plot(np.convolve(c, np.ones(25) / 25, "valid"), label=k, lw=1.2)
ax[1].set_title("Смена правил туда-обратно в DoorKey и Crossing,\nучитель всё время учит старому")
ax[1].set_xlabel("затронутое событие после смены (старое правило теперь неверно)"); ax[1].set_ylim(0, 1.02); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(RESULTS, "v4_organism.png"), dpi=110)
