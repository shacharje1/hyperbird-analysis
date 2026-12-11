"""Early vs late rate of the main change trend (trend PC1 from trend_clusters.py), per disk, against the known check.
Usage: timing_vs_check.py TREND_DIR [--check ThompsonSeedless] [--split 3]
Reads TREND_DIR/trend_data.npz, writes timing_vs_TS.csv/.png there."""
import sys, argparse
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
ap=argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--check',default='ThompsonSeedless'); ap.add_argument('--split',type=float,default=3); a=ap.parse_args()
z=np.load(f'{a.dir}/trend_data.npz', allow_pickle=True)
S=z['scores'][:,:,0]; later=z['later']; disks=z['disks']
t=np.r_[0.5,later]; P=np.c_[np.zeros(len(S)),S]; m=np.searchsorted(t,a.split)
early=(P[:,m]-P[:,0])/(t[m]-t[0]); late=(P[:,-1]-P[:,m])/(t[-1]-t[m])
lab=[d.replace('sKarad_','').replace(a.check,'TS') for d in disks]; ts=[i for i,l in enumerate(lab) if l.startswith('TS')]
E=np.c_[early,late]; sd=E.std(0); tsm=E[ts].mean(0)
pd.DataFrame(dict(disk=lab,early_rate=early.round(1),late_rate=late.round(1))).sort_values('late_rate',ascending=False).to_csv(f'{a.dir}/timing_vs_TS.csv',index=False)
fig,ax=plt.subplots(figsize=(8.5,7)); ax.axhline(0,color='0.7',lw=.6); ax.axvline(0,color='0.7',lw=.6)
for i,(x,y) in enumerate(E):
    c='k' if i in ts else ('#eb6834' if lab[i].endswith('258') else '#2a78d6')
    ax.scatter(x,y,s=60 if i in ts else 28,color=c,marker='D' if i in ts else 'o',zorder=3); ax.annotate(lab[i],(x,y),fontsize=6.5,xytext=(3,2),textcoords='offset points')
for r in (1,2): ax.add_patch(Ellipse(tsm,2*r*sd[0],2*r*sd[1],fill=False,ls='--',color='k',alpha=.5))
ax.set_xlabel(f'early change rate, {t[0]:g}→{t[m]:g} dpi (main trend score per day)'); ax.set_ylabel(f'late change rate, {t[m]:g}→{t[-1]:g} dpi (per day)')
ax.set_title('Timing of the main spectral trend (TS-like brightening)\nblack ◆ = known susceptible check; dashed = 1 and 2 panel-SD from it',fontsize=10)
fig.tight_layout(); fig.savefig(f'{a.dir}/timing_vs_TS.png',dpi=140)
