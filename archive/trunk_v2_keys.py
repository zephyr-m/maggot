"""
Ствол и отростки, v2: ствол сам узнаёт ситуацию.
Номера игры больше нет. Каждый шаг агент видит только шумный вектор ситуации
(как выход восприятия), и каждый раз он немного другой.
Хранилище правил: прототипы ситуаций (ключ-вектор) -> Beta по каждому цвету.
  * близко к известному прототипу  -> это та же ситуация, правило берётся оттуда
  * далеко от всех                 -> новая ситуация, заводится новый прототип,
                                      стартовое мнение берётся у похожих соседей (перенос)
  * быстрый флаг ошибки + «сон» раз в 50 шагов сбивает устаревшие правила
Сравнение: MLP и MLP+EWC на тех же шумных векторах.
"""
import os
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
import numpy as np, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

G, C, FAM, D = 30, 4, 5, 16
BLOCK, SEEDS, NOISE, OBS = 200, 5, 0.05, 0.15
TAU, SIGMA, PRIOR = 1.2, 1.5, 2.0

class Keys:
    def __init__(s):
        s.M=np.zeros((0,D)); s.cnt=np.zeros(0); s.A=np.zeros((0,C)); s.B=np.zeros((0,C))
        s.F=np.zeros((0,C)); s.N=np.zeros((0,C)); s.t=0
    def _near(s,x):
        if len(s.M)==0: return None, np.inf, np.zeros(0)
        d=np.linalg.norm(s.M-x,axis=1); j=int(d.argmin()); return j,d[j],d
    def _prior(s,d,c,excl):
        if len(d)==0: return .5
        w=np.exp(-d**2/(2*SIGMA**2))
        if excl is not None: w[excl]=0
        p=(s.A[:,c]+.5)/(s.A[:,c]+s.B[:,c]+1)
        return .5 if w.sum()<1e-6 else float((w*p).sum()/w.sum())
    def prob(s,x,c):
        j,dj,d=s._near(x)
        if j is None or dj>=TAU: return s._prior(d,c,None)
        m=s._prior(d,c,j)
        return (s.A[j,c]+PRIOR*m)/(s.A[j,c]+s.B[j,c]+PRIOR)
    def update(s,x,c,y):
        p=s.prob(x,c)
        j,dj,d=s._near(x)
        if j is None or dj>=TAU:                       # новая ситуация
            s.M=np.vstack([s.M,x]); s.cnt=np.append(s.cnt,0)
            for name in "ABFN": setattr(s,name,np.vstack([getattr(s,name),np.zeros(C)]))
            j=len(s.M)-1
        s.cnt[j]+=1; s.M[j]+=(x-s.M[j])/s.cnt[j]       # ключ = среднее увиденного
        if (p>.5)!=y: s.F[j,c]+=1
        s.N[j,c]+=1; s.A[j,c]+=y; s.B[j,c]+=1-y; s.t+=1
        if s.t%50==0:
            st=(s.F>=3)&(s.F/np.maximum(s.N,1)>.4)
            s.A[st]*=.05; s.B[st]*=.05; s.F[:]=0; s.N[:]=0
    def end_block(s): pass

class MLP:
    def __init__(s,din,lam=0.,h=64,lr=.05,seed=0):
        r=np.random.default_rng(seed)
        s.W1=r.normal(0,1/np.sqrt(din),(din,h)); s.b1=np.zeros(h); s.W2=r.normal(0,1/np.sqrt(h),h); s.b2=0.
        s.lam,s.lr=lam,lr; s.F=None; s.anchor=None; s.buf=[]
    def params(s): return [s.W1,s.b1,s.W2,np.array([s.b2])]
    def fwd(s,x):
        h=np.maximum(0,x@s.W1+s.b1); z=h@s.W2+s.b2; return h,1/(1+np.exp(-np.clip(z,-30,30)))
    def prob(s,x): return s.fwd(x)[1]
    def grads(s,x,y):
        h,p=s.fwd(x); dz=p-y; dh=dz*s.W2*(h>0)
        return [np.outer(x,dh),dh,dz*h,np.array([dz])]
    def update(s,x,y):
        gs=s.grads(x,y); s.buf.append(x)
        if len(s.buf)>BLOCK: s.buf.pop(0)
        for i,(P,gr) in enumerate(zip(s.params(),gs)):
            if s.F is not None: gr=gr+s.lam*s.F[i]*(P-s.anchor[i])
            n=np.linalg.norm(gr)
            if n>2: gr=gr*2/n
            if i==3: s.b2-=s.lr*gr[0]
            else: P-=s.lr*gr
    def end_block(s):
        if s.lam==0: return
        Fn=[np.zeros_like(P) for P in s.params()]
        for x in s.buf[-100:]:
            p=s.prob(x)
            for yy,w in ((1,p),(0,1-p)):
                for i,gr in enumerate(s.grads(x,yy)): Fn[i]+=w*gr**2/100
        s.F=Fn if s.F is None else [.9*a+b for a,b in zip(s.F,Fn)]
        s.anchor=[P.copy() for P in s.params()]

def ece(p,y,bins=10):
    p,y=np.array(p),np.array(y); conf=np.maximum(p,1-p); hit=((p>.5)==y); e=0
    edges=np.linspace(.5,1.0000001,bins+1)
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=(conf>=lo)&(conf<hi)
        if m.any(): e+=m.mean()*abs(conf[m].mean()-hit[m].mean())
    return e

def run(seed):
    rng=np.random.default_rng(seed)
    fam_rules=rng.integers(0,2,(FAM,C)); fam_vec=rng.normal(0,1,(FAM,D)); fam=rng.integers(0,FAM,G)
    rules=fam_rules[fam].copy(); emb=fam_vec[fam]+rng.normal(0,.3,(G,D))
    obs=lambda g: emb[g]+rng.normal(0,OBS,D)
    agents={"Ствол+ключи+сон":Keys(),"MLP":MLP(D+C,0,seed=seed),"MLP+EWC λ=10":MLP(D+C,10,seed=seed),"MLP+EWC λ=100":MLP(D+C,100,seed=seed)}
    P=lambda k,a,x,c: a.prob(x,c) if k.startswith("Ствол") else a.prob(np.concatenate([x,np.eye(C)[c]]))
    L={k:{"seen":[],"p":[],"y":[],"zs":[],"adapt":[]} for k in agents}
    def acc_on(k,a,games,reps=5):
        return np.mean([(P(k,a,obs(g),c)>.5)==rules[g,c] for g in games for c in range(C) for _ in range(reps)])
    order=list(rng.permutation(G)); flipped=set(rng.choice(G,G//2,replace=False))
    for pas in (0,1):
        for bi,g in enumerate(order):
            if pas==1 and g in flipped: rules[g]=1-rules[g]
            for t in range(BLOCK):
                c=rng.integers(C); x=obs(g); y=rules[g,c] if rng.random()>NOISE else 1-rules[g,c]
                for k,a in agents.items():
                    p=P(k,a,x,c); hit=(p>.5)==rules[g,c]
                    L[k]["p"].append(p); L[k]["y"].append(rules[g,c])
                    if pas==0 and t<20: L[k]["zs"].append(hit)
                    if pas==1 and g in flipped: L[k]["adapt"].append((t,hit))
                    if k.startswith("Ствол"): a.update(x,c,y)
                    else: a.update(np.concatenate([x,np.eye(C)[c]]),y)
            for k,a in agents.items():
                a.end_block()
                if pas==0: L[k]["seen"].append(acc_on(k,a,order[:bi+1],2))
    for k,a in agents.items():
        L[k]["final"]=acc_on(k,a,range(G))
        L[k]["flip"]=acc_on(k,a,[g for g in range(G) if g in flipped])
        L[k]["keep"]=acc_on(k,a,[g for g in range(G) if g not in flipped])
    L["Ствол+ключи+сон"]["protos"]=len(agents["Ствол+ключи+сон"].M)
    return L

R=[run(s) for s in range(SEEDS)]
names=[k for k in R[0]]
S={}
def adapt_curve(k):
    ad=np.zeros(BLOCK); cnt=np.zeros(BLOCK)
    for r in R:
        for t,h in r[k]["adapt"]: ad[t]+=h; cnt[t]+=1
    return ad/cnt
for k in names:
    sm=np.convolve(adapt_curve(k),np.ones(10)/10,"valid"); idx=np.where(sm>=.85)[0]
    S[k]={"точность по пройденным играм, конец 1-го прохода":round(np.mean([r[k]["seen"][-1] for r in R]),3),
          "точность по всем играм в конце":round(np.mean([r[k]["final"] for r in R]),3),
          "  перевёрнутые игры":round(np.mean([r[k]["flip"] for r in R]),3),
          "  неизменённые игры":round(np.mean([r[k]["keep"] for r in R]),3),
          "первые 20 шагов новой игры (перенос)":round(np.mean([np.mean(r[k]["zs"]) for r in R]),3),
          "шагов до 85% после переворота":int(idx[0]) if len(idx) else "не дошла",
          "ECE":round(np.mean([ece(r[k]["p"],r[k]["y"]) for r in R]),3)}
S["Ствол+ключи+сон"]["сколько ситуаций нашёл сам (истинных 30)"]=round(np.mean([r["Ствол+ключи+сон"]["protos"] for r in R]),1)
print(json.dumps(S,ensure_ascii=False,indent=1))
json.dump(S,open(os.path.join(RESULTS, "v2_results.json"),"w"),ensure_ascii=False,indent=1)

fig,ax=plt.subplots(1,2,figsize=(13,4.5))
for k in names:
    ax[0].plot(np.arange(1,G+1),np.mean([r[k]["seen"] for r in R],0),label=k)
    ax[1].plot(np.convolve(adapt_curve(k),np.ones(10)/10,"valid"),label=k)
ax[0].set_title("Забывание (без номера игры, только шумный вектор)"); ax[0].set_xlabel("сколько игр пройдено"); ax[0].set_ylim(.4,1.02); ax[0].legend(fontsize=8)
ax[1].set_title("Адаптация после переворота правил"); ax[1].set_xlabel("шаг внутри блока"); ax[1].set_ylim(0,1.02); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(RESULTS, "v2_keys.png"),dpi=110)
