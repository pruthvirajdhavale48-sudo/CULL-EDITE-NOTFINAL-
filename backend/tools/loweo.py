"""Phase 2 — LEAVE-ONE-WEDDING-OUT evaluation. The only protocol that tells the truth.

Every earlier number was measured inside one wedding (a held-out camera from the same
shoot) and every one of them collapsed on new weddings. Here each wedding takes a turn as
the test set while the model trains on the other nine, so the score answers the question
that actually matters: how will this behave on the NEXT wedding?

A slider ships as ML only if it beats the best constant, averaged over all ten folds AND
on a majority of individual weddings. Anything else ships as its training constant.
"""
import sys, json, collections, numpy as np
sys.path.insert(0, "/Volumes/Work/CULL&EDIT/backend")
from app.training.regressor_numpy import HeteroscedasticRidge
from app.training.develop_params import TARGET_NAMES

S="/private/tmp/claude-501/-Volumes-Work-CULL-EDIT/0fe5b371-37df-4089-a3a4-ad042260079e/scratchpad"
d=np.load(f"{S}/corpus.npz", allow_pickle=True)
weds=sorted({k.split("|",1)[1] for k in d.files if k.startswith("X|")})
TARGETS=["temp_delta","tint_delta","exposure","contrast","highlights","shadows","whites","blacks"]
IDX={t:TARGET_NAMES.index(t) for t in TARGETS}
print(f"{len(weds)} weddings, {sum(d[f'X|{w}'].shape[0] for w in weds)} photos, "
      f"{d[f'X|{weds[0]}'].shape[1]} features\n")

L2_GRID=[0.5, 5, 50, 500, 5000]
rows=collections.defaultdict(dict)

for t in TARGETS:
    j=IDX[t]
    fold_model, fold_mean, fold_med, wins = [], [], [], 0
    for held in weds:
        tr=[w for w in weds if w!=held]
        Xtr=np.vstack([d[f"X|{w}"] for w in tr]); Ytr=np.vstack([d[f"Y|{w}"] for w in tr]); Mtr=np.vstack([d[f"M|{w}"] for w in tr])
        Xva=d[f"X|{held}"]; Yva=d[f"Y|{held}"]; Mva=d[f"M|{held}"]
        ok_tr=Mtr[:,j]; ok_va=Mva[:,j]
        if ok_tr.sum()<200 or ok_va.sum()<50: continue
        ytr=Ytr[ok_tr,j]; yva=Yva[ok_va,j]
        # l2 picked on an INNER split of the training weddings only — never the held-out one
        inner_h=tr[len(tr)//2]
        itr=[w for w in tr if w!=inner_h]
        Xi=np.vstack([d[f"X|{w}"] for w in itr]); Yi=np.vstack([d[f"Y|{w}"] for w in itr]); Mi=np.vstack([d[f"M|{w}"] for w in itr])
        Xh=d[f"X|{inner_h}"]; Yh=d[f"Y|{inner_h}"]; Mh=d[f"M|{inner_h}"]
        best_l2, best = L2_GRID[0], float("inf")
        for l2 in L2_GRID:
            if Mi[:,j].sum()<200 or Mh[:,j].sum()<30: continue
            m=HeteroscedasticRidge(l2=l2).fit(Xi[Mi[:,j]], np.stack([Yi[Mi[:,j],j]]*len(TARGET_NAMES),1))
            p,_=m.predict(Xh[Mh[:,j]])
            e=float(np.mean(np.abs(Yh[Mh[:,j],j]-p[:,j])))
            if e<best: best, best_l2 = e, l2
        m=HeteroscedasticRidge(l2=best_l2).fit(Xtr[ok_tr], np.stack([ytr]*len(TARGET_NAMES),1))
        p,_=m.predict(Xva[ok_va])
        mm=float(np.mean(np.abs(yva-p[:,j])))
        c_mean=float(np.mean(np.abs(yva-ytr.mean()))); c_med=float(np.mean(np.abs(yva-np.median(ytr))))
        fold_model.append(mm); fold_mean.append(c_mean); fold_med.append(c_med)
        if mm < min(c_mean,c_med): wins+=1
    if not fold_model: continue
    rows[t]=dict(model=float(np.mean(fold_model)), mean=float(np.mean(fold_mean)),
                 med=float(np.mean(fold_med)), wins=wins, folds=len(fold_model))

print(f"{'target':<12}{'folds':>6}{'model':>10}{'mean-c':>10}{'median-c':>10}{'best const':>11}"
      f"{'gain':>8}{'wins':>7}   VERDICT")
print("-"*94)
decision={}
for t in TARGETS:
    r=rows.get(t)
    if not r: print(f"{t:<12}  insufficient data"); continue
    bc=min(r["mean"],r["med"]); gain=(bc-r["model"])/bc*100
    ship = gain>3.0 and r["wins"]>=r["folds"]*0.6
    decision[t]="ML" if ship else "CONST"
    print(f"{t:<12}{r['folds']:>6}{r['model']:>10.3f}{r['mean']:>10.3f}{r['med']:>10.3f}"
          f"{bc:>11.3f}{gain:>+7.1f}%{r['wins']:>4}/{r['folds']}   "
          f"{'SHIP ML' if ship else 'ship CONSTANT'}")
json.dump({"decision":decision,"rows":rows}, open(f"{S}/loweo.json","w"), indent=1)
print("\nDONE_LOWEO")
