import json,csv
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as tick
import numpy as np
arms=['adam','momentum','graft']
colors=['#536980','#cc6700','#007d73']
fig,axs=plt.subplots(1,2,figsize=(11,4.4),gridspec_kw={'width_ratios':[1.55,1]},layout='constrained')
fixed=json.load(open('fixed-summary.json'))['results']
x=np.arange(1,26)
series=[]
for a,c,label in zip(arms,colors,['AdamW','Momentum','Grafting']):
 raw=[json.loads(l) for l in open(a+'-formal/driver.jsonl')]
 loss=[-d['data']['critic/advantages/mean_sum_over_k'] for d in raw]
 assert loss==[d['loss'] for d in json.load(open(a+'-formal/trajectory.json'))]
 series.append(loss)
 axs[0].plot(x,loss,c=c,label=label,marker='o',ms=3,lw=2)
 vals=[fixed[a+'_'+str(i)]['loss'] for i in (10,25)]
 axs[1].plot([10,25],vals,c=c,marker='o',lw=2)
 for t,v in zip((10,25),vals):axs[1].text(t+(-1 if t==10 else 1),v,f'{v:.5f}',va='center',ha='right' if t==10 else 'left',color=c,fontsize=10)
axs[0].set(yscale='log',xticks=[1,5,10,15,20,25],xlim=(.4,25.6))
axs[0].set_yticks([.004,.008,.016,.032,.064,.128])
axs[0].yaxis.set_major_formatter(tick.FormatStrFormatter('%.3f'))
axs[0].legend(frameon=False)
axs[1].set(xticks=[10,25],xlim=(.5,34.5),ylim=(.094,.098))
axs[1].text(.05,.91,'Base   0.13668   (off scale)',transform=axs[1].transAxes,color='#536980')
for ax,title in zip(axs,['Online OPD loss  ·  log scale','Fixed-prefix loss  ·  32 questions']):
 ax.set_title(title,loc='left',fontsize=12,pad=10)
 ax.set_xlabel('Step')
 ax.spines[['right','top','left']].set_visible(False)
 ax.grid(axis='y',alpha=.22)
 ax.tick_params(axis='both',which='both',length=0,pad=6)
fig.suptitle('Qwen3-4B    /    2,048-token training cap',fontsize=15,weight='bold')
fig.savefig('loss25.png',dpi=155)
with open('loss25.csv','w') as f:
 w=csv.writer(f);w.writerow(['step',*arms]);w.writerows(zip(x,*series))
