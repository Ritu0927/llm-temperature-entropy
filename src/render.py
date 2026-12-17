"""Rebuild all display figures offline from the two aggregate tables."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ink, teal, amber = '#102942', '#007C79', '#B84B20'
plt.rcParams.update({'font.size':11, 'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.edgecolor':'#BCD0D9'})
cfg = json.loads(Path('config/sweep.json').read_text())
data = pd.read_csv('results/curves.csv')
onset = pd.read_csv('results/onset.csv', index_col=0).iloc[:,0]
h = data.pivot(index='temperature',columns='model',values='bits')
assert list(h.columns) == list(cfg['models']) == list(onset.index)
assert list(h.index) == cfg['temperatures'] and data.n.eq(cfg['prompt_count']).all()
assert data.disorder.between(0,1).all() and np.isfinite(h).all().all()
avg = h.mean(axis=1)
assert (h.iloc[-1] > h.iloc[0]).all()
assert avg.idxmax() == .85
np.testing.assert_equal(avg.loc[[0,.85,1]].round(3).values, [1.300,3.589,3.426])
rates = data.groupby('model').disorder.mean()
for m in h:
    print(f'| {m} | {h[m].iloc[0]:.3f} | {h[m].iloc[-1]:.3f} | {rates[m]:.1%} | {onset[m]:.3f} |')


def save(fig, name):
    fig.savefig(f'figures/{name}.png', dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)


fig = plt.figure(figsize=(12,2.55),facecolor=ink)
fig.text(.045,.76,'UNPUBLISHED RESEARCH     /     LLM EVALUATION',color='#6BE0CB',weight='bold')
fig.text(.043,.43,'Temperature & entropy',fontsize=30,color='white',weight='bold')
fig.text(.045,.19,'8 models     /     21 temperatures     /     1,680 generations',color='#CEE0EC',fontsize=13)
ax = fig.add_axes([.63,.15,.33,.71])
ax.axis('off')
ax.plot(h, color='#6989A3',lw=1,alpha=.65)
ax.plot(avg,color='#6BE0CB',lw=3,marker='o',ms=3)
save(fig,'banner')

fig, axes = plt.subplots(2,4,figsize=(13,6),sharex=True,sharey=True)
fig.subplots_adjust(left=.065,right=.98,top=.78,bottom=.13,hspace=.42,wspace=.15)
fig.text(.04,.91,'Sentence-pattern diversity across the sweep',fontsize=20,weight='bold')
fig.text(.04,.845,'Each point averages 10 prompts. The dashed line shows the eight-model mean at each temperature.')
for ax,m in zip(axes.flat,h):
    ax.set_title(m,loc='left',weight='bold',fontsize=12)
    ax.grid(axis='y',color='#E2EBEF')
    ax.plot(avg,'--',color='#778DA0',lw=1.6)
    ax.plot(h[m],color=teal,marker='o',ms=3,lw=2)
    ax.set(ylim=(0,4.25),xticks=[0,.5,1],yticks=range(5))
fig.supxlabel('Decoding temperature',fontsize=12)
fig.supylabel('Mean symbolic entropy (bits)',fontsize=12)
save(fig,'entropy')

fig,(a,b) = plt.subplots(1,2,figsize=(13,5.9),gridspec_kw={'width_ratios':[1,1.22]})
fig.subplots_adjust(left=.14,right=.975,top=.79,bottom=.21,wspace=.58)
fig.text(.035,.91,'When do repeating endings disappear?',fontsize=20,weight='bold')
fig.text(.035,.845,'Left: first temperature without a detected repeat, averaged over prompts.   Right: similarity of mean entropy curves.')
s = onset.sort_values()
a.barh(s.index,s,color=amber,height=.55)
for i,v in enumerate(s):
    a.text(v+.006,i,f'{v:.3f}',va='center')
a.set(xlim=(0,.32),xlabel='Mean first crossing (T*)')
a.set_axisbelow(True)
a.grid(axis='x',color='#E2EBEF')
r = h[s.index].corr()
b.imshow(r,cmap='PuBuGn',vmin=0,vmax=1,aspect='auto')
b.set_xticks(range(8),[x.split()[0] for x in s.index],rotation=35,ha='right',fontsize=9)
b.set_yticks(range(8),s.index,fontsize=10)
for (i,j),v in np.ndenumerate(r.values):
    b.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=9,color='white' if v>.66 else ink)
fig.text(.035,.035,'Pearson r across 21 shared temperature settings. Common trends can inflate similarity. No significance tests.',fontsize=10)
save(fig,'comparison')
