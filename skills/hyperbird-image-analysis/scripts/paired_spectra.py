"""Paired difference-in-differences spectrum for leaf-pair designs (one disk per isolate per leaf).
DiD(leaf, t, band) = [R258 - RG19](t) - [R258 - RG19](first time point), as % of the leaf's mean reflectance.
Median across REN1+ leaves with a 95% bootstrap CI (resampling leaves) and sign-test-free Wilcoxon per band, BH-FDR.
Usage: paired_spectra.py SPECTRA.csv SUMMARY.csv OUTDIR [--snv]"""
import sys, argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from design import annotate

def bh(p):
    p=np.asarray(p); o=np.argsort(p); m=len(p); q=p[o]*m/np.arange(1,m+1); q=np.minimum.accumulate(q[::-1])[::-1]; r=np.empty(m); r[o]=q.clip(max=1); return r

ap=argparse.ArgumentParser(); ap.add_argument("spectra"); ap.add_argument("summary"); ap.add_argument("outdir"); ap.add_argument("--snv",action="store_true"); a=ap.parse_args()
out=Path(a.outdir); out.mkdir(parents=True,exist_ok=True)
sp=pd.read_csv(a.spectra); sm=pd.read_csv(a.summary)[["folder","name","low_tissue"]]
sp=sp.merge(sm,on=["folder","name"]); sp=sp[~sp.low_tissue.astype(bool)]
wcols=list(sp.columns[5:-1]); wl=np.array(wcols,float); X=sp[wcols].values.astype(float)
band=(wl>=420)&(wl<=900); wl=wl[band]; X=X[:,band]
if a.snv: X=(X-X.mean(1,keepdims=True))/X.std(1,keepdims=True)
meta=annotate(sp[["folder","name","group","cond","rep"]].copy()).reset_index(drop=True)
meta["geno"]=meta.name.str.extract(r"_(T1[67]_\d+|ThompsonSeedless)_")[0]
meta["t"]=meta.dpi.str.extract(r"([\d.]+)")[0].astype(float)
times=sorted(meta.t.unique()); t0=times[0]
key={(g,t,c):i for i,(g,t,c) in enumerate(zip(meta.geno,meta.t,meta.cond))}
grp=dict(zip(meta.geno,meta.group))
res={}
for t in times[1:]:
    rows=[];names=[]
    for g in sorted(set(meta.geno)):
        ks=[(g,t,"258"),(g,t,"G19"),(g,t0,"258"),(g,t0,"G19")]
        if all(k in key for k in ks):
            i=[key[k] for k in ks]; scale=1 if a.snv else X[i].mean(0)
            rows.append(((X[i[0]]-X[i[1]])-(X[i[2]]-X[i[3]]))/scale*(1 if a.snv else 100)); names.append(g)
    D=np.array(rows); names=np.array(names); isp=np.array([grp[n]=="REN1+" for n in names])
    res[t]=(D,names,isp)
fig,axs=plt.subplots(1,len(res),figsize=(3.6*len(res),3.8),sharey=True)
rng=np.random.default_rng(0); summ=[]
for ax,(t,(D,names,isp)) in zip(axs,res.items()):
    P=D[isp]; med=np.median(P,0)
    boot=np.array([np.median(P[rng.integers(0,len(P),len(P))],0) for _ in range(1000)])
    lo,hi=np.percentile(boot,[2.5,97.5],0)
    p=np.array([wilcoxon(P[:,j]).pvalue for j in range(P.shape[1])]); q=bh(p)
    ax.fill_between(wl,lo,hi,color="C0",alpha=.25); ax.plot(wl,med,color="C0",lw=1.5,label=f"REN1+ median, n={len(P)}")
    for j,(n,r) in enumerate(zip(names[~isp],D[~isp])):
        ax.plot(wl,r,color="k" if "Thompson" in n else "C3",lw=.8,alpha=.8,label=("TS" if "Thompson" in n else "REN1- (each)") if j<2 else None)
    sig=q<0.05; ax.scatter(wl[sig],np.full(sig.sum(),ax.get_ylim()[0] if False else 0),s=2,color="C1")
    ax.axhline(0,color="grey",lw=.6); ax.set_title(f"{t:g} dpi"); ax.set_xlabel("nm")
    summ.append(dict(dpi=t,n=len(P),bands_fdr05=int(sig.sum()),nm_fdr05=(f"{wl[sig].min():.0f}-{wl[sig].max():.0f}" if sig.any() else ""),
                     median_vis_420_680=np.median(med[(wl<=680)]),median_rededge_690_730=np.median(med[(wl>=690)&(wl<=730)]),median_nir_750_900=np.median(med[wl>=750])))
axs[0].set_ylabel("SNV units" if a.snv else "% of reflectance"); axs[0].legend(fontsize=6)
fig.suptitle(f"(258 - G19) on the same leaf, change since {t0:g} dpi{' (SNV)' if a.snv else ''}; band 95% CI over leaves; orange dots = BH-FDR < 0.05")
fig.tight_layout(); fig.savefig(out/f"paired_spectra{'_snv' if a.snv else ''}.png",dpi=120)
s=pd.DataFrame(summ); s.to_csv(out/f"paired_spectra{'_snv' if a.snv else ''}.csv",index=False); print(s.round(3).to_string(index=False))
