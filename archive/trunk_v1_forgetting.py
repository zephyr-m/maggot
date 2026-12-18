"""
Ствол и отростки, v1: тест на забывание.
30 игр идут блоками по очереди (как жизнь: сначала одна игра, потом другая).
Второй проход: у половины игр правила перевернулись.
Сравнение: Правила+сон | MLP | MLP+EWC (стандартная защита от забывания).
Игры кодируются плотными векторами (как реальные контексты), игры одной «семьи» похожи.
"""
import os
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
import numpy as np, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

G, C, FAM, D = 30, 4, 5, 16
BLOCK, SEEDS, NOISE = 200, 5, 0.05

class Rules:  # явная таблица правил, Beta + флаги + сон
    def __init__(s): s.a=np.ones((G,C)); s.b=np.ones((G,C)); s.f=np.zeros((G,C)); s.n=np.zeros((G,C)); s.t=0
    def prob(s,g,c): return s.a[g,c]/(s.a[g,c]+s.b[g,c])
    def table(s): return s.a/(s.a+s.b)
    def update(s,g,c,y):
        if (s.prob(g,c)>.5)!=y: s.f[g,c]+=1
        s.n[g,c]+=1; s.a[g,c]+=y; s.b[g,c]+=1-y; s.t+=1
        if s.t%50==0:
            st=(s.f>=3)&(s.f/np.maximum(s.n,1)>.4)
            s.a[st]=1+(s.a[st]-1)*.05; s.b[st]=1+(s.b[st]-1)*.05; s.f[:]=0; s.n[:]=0
    def end_block(s,*a): pass

class MLP:  # numpy-MLP, онлайн SGD, опционально EWC
    def __init__(s,din,lam=0.,h=64,lr=.05,seed=0):
        r=np.random.default_rng(seed)
        s.W1=r.normal(0,1/np.sqrt(din),(din,h)); s.b1=np.zeros(h); s.W2=r.normal(0,1/np.sqrt(h),h); s.b2=0.
        s.lam,s.lr=lam,lr; s.F=None; s.anchor=None; s.buf=[]
    def params(s): return [s.W1,s.b1,s.W2,np.array([s.b2])]
    def fwd(s,x):
        h=np.maximum(0,x@s.W1+s.b1); z=h@s.W2+s.b2; return h,1/(1+np.exp(-np.clip(z,-30,30)))
    def prob(s,x): return s.fwd(x)[1]
    def grads(s,x,y):
        h,p=s.fwd(x); dz=p-y
        gW2=dz*h; gb2=dz; dh=dz*s.W2*(h>0)
        return [np.outer(x,dh),dh,gW2,np.array([gb2])]
    def update(s,x,y):
        gs=s.grads(x,y); s.buf.append(x)
        if len(s.buf)>BLOCK: s.buf.pop(0)
        for i,(P,gr) in enumerate(zip(s.params(),gs)):
            if s.F is not None: gr=gr+s.lam*s.F[i]*(P-s.anchor[i])
            n=np.linalg.norm(gr)
            if n>2: gr=gr*2/n                      # клиппинг, чтобы EWC не взрывался
            if i==3: s.b2-=s.lr*gr[0]
            else: P-=s.lr*gr
    def end_block(s):
        if s.lam==0: return
        Fn=[np.zeros_like(P) for P in s.params()]
        for x in s.buf[-100:]:
            p=s.prob(x)
            for yy,w in ((1,p),(0,1-p)):
                for i,gr in enumerate(s.grads(x,yy)): Fn[i]+=w*gr**2/100
        s.F=Fn if s.F is None else [.9*a+b for a,b in zip(s.F,Fn)]   # online EWC (γ=0.9)
        s.anchor=[P.copy() for P in s.params()]

def ece(p,y,bins=10):
    p,y=np.array(p),np.array(y); conf=np.maximum(p,1-p); hit=((p>.5)==y); e=0
    edges=np.linspace(.5,1.0000001,bins+1)
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(conf>=lo)&(conf<hi)
        if m.any(): e+=m.mean()*abs(conf[m].mean()-hit[m].mean())
    return e

def run(seed, lam_list):
    rng=np.random.default_rng(seed)
    fam_rules=rng.integers(0,2,(FAM,C)); fam_vec=rng.normal(0,1,(FAM,D))
    fam=rng.integers(0,FAM,G)
    rules=fam_rules[fam].copy()
    emb=fam_vec[fam]+rng.normal(0,.3,(G,D))
    X=lambda g,c: np.concatenate([emb[g],np.eye(C)[c]])
    agents={"Правила+сон":Rules(),"MLP":MLP(D+C,0,seed=seed)}
    for l in lam_list: agents[f"MLP+EWC λ={l}"]=MLP(D+C,l,seed=seed)
    L={k:{"seen_acc":[],"p":[],"y":[],"zs":[],"adapt":[],"final":None} for k in agents}
    def acc_on(k,a,games):
        tot=[]
        for g in games:
            for c in range(C):
                p=a.prob(g,c) if k=="Правила+сон" else a.prob(X(g,c))
                tot.append((p>.5)==rules[g,c])
        return np.mean(tot)
    order=list(rng.permutation(G))
    flipped=set(rng.choice(G,G//2,replace=False))
    for pas in (0,1):
        for bi,g in enumerate(order):
            if pas==1 and g in flipped: rules[g]=1-rules[g]
            for t in range(BLOCK):
                c=rng.integers(C); y=rules[g,c] if rng.random()>NOISE else 1-rules[g,c]
                for k,a in agents.items():
                    p=a.prob(g,c) if k=="Правила+сон" else a.prob(X(g,c))
                    hit=(p>.5)==rules[g,c]
                    L[k]["p"].append(p); L[k]["y"].append(rules[g,c])
                    if pas==0 and t<20: L[k]["zs"].append(hit)          # первые шаги в новой игре
                    if pas==1 and g in flipped: L[k]["adapt"].append((t,hit))
                    if k=="Правила+сон": a.update(g,c,y)
                    else: a.update(X(g,c),y)
            for k,a in agents.items():
                a.end_block()
                if pas==0: L[k]["seen_acc"].append(acc_on(k,a,order[:bi+1]))
    for k,a in agents.items():
        L[k]["final"]=acc_on(k,a,range(G))
        L[k]["final_flip"]=acc_on(k,a,[g for g in range(G) if g in flipped])
        L[k]["final_keep"]=acc_on(k,a,[g for g in range(G) if g not in flipped])
    return L

LAMS=[10,100,1000]
R=[run(s,LAMS) for s in range(SEEDS)]
names=list(R[0].keys())
S={}
for k in names:
    ad=np.zeros(BLOCK); cnt=np.zeros(BLOCK)
    for r in R:
        for t,h in r[k]["adapt"]: ad[t]+=h; cnt[t]+=1
    ad=ad/cnt; sm=np.convolve(ad,np.ones(10)/10,"valid"); idx=np.where(sm>=.85)[0]
    S[k]={
     "точность по всем пройденным играм в конце 1-го прохода":round(np.mean([r[k]["seen_acc"][-1] for r in R]),3),
     "точность по всем играм в самом конце":round(np.mean([r[k]["final"] for r in R]),3),
     "  из них: игры с перевёрнутыми правилами":round(np.mean([r[k]["final_flip"] for r in R]),3),
     "  из них: игры без изменений":round(np.mean([r[k]["final_keep"] for r in R]),3),
     "точность в первые 20 шагов новой игры (перенос)":round(np.mean([np.mean(r[k]["zs"]) for r in R]),3),
     "шагов до 85% после переворота правил":int(idx[0]) if len(idx) else "не дошла",
     "ECE":round(np.mean([ece(r[k]["p"],r[k]["y"]) for r in R]),3)}
print(json.dumps(S,ensure_ascii=False,indent=1))
json.dump(S,open(os.path.join(RESULTS, "v1_results.json"),"w"),ensure_ascii=False,indent=1)

fig,ax=plt.subplots(1,2,figsize=(13,4.5))
for k in names:
    ax[0].plot(np.arange(1,G+1),np.mean([r[k]["seen_acc"] for r in R],0),label=k)
    ad=np.zeros(BLOCK); cnt=np.zeros(BLOCK)
    for r in R:
        for t,h in r[k]["adapt"]: ad[t]+=h; cnt[t]+=1
    ax[1].plot(np.convolve(ad/cnt,np.ones(10)/10,"valid"),label=k)
ax[0].set_title("Забывание: точность по всем уже пройденным играм"); ax[0].set_xlabel("сколько игр пройдено"); ax[0].set_ylim(.4,1.02); ax[0].legend(fontsize=8)
ax[1].set_title("Адаптация, когда правила игры перевернулись"); ax[1].set_xlabel("шаг внутри блока"); ax[1].set_ylim(0,1.02); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(RESULTS, "v1_forgetting.png"),dpi=110)
