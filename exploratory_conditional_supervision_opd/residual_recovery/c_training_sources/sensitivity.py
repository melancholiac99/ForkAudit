import numpy as np
from data import HERE,save
from summarize import detail


def main():
    t=np.load(HERE/'targets.npz')['targets']
    y=np.load(HERE/'responses.npz')
    g=t[:,4].astype(bool)
    strong=(-t[:,6]>1e-6)&(-t[:,6]>=.1*t[:,5])
    fp32=np.load(HERE/'score_check.npz')['same_signs']
    out=dict(native_grid_median_reversed_ratio=float(np.median((-t[g,6])/t[g,5])),
             same_signs_census=int(fp32.sum()))
    for k,m in enumerate(('first_order','adamw')):
        out[m]={}
        for name,cut in [('strong',strong),('fp32_confirmed',fp32)]:
            sel=g&cut
            out[m][name]=detail(t[sel],y['self_grid'][cut[g],k],y['trajectory'][sel,k],y['full'][sel,k])
    save(HERE/'sensitivity.json',out)


if __name__=='__main__':main()
