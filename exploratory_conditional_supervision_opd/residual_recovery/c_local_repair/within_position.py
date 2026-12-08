"""Post-hoc readout: opposite deletion effects within the very same optimizer run."""
from pathlib import Path
import json
import numpy as np
from summarize import estimate, sigmoid

HERE=Path(__file__).resolve().parent

def main():
    with np.load(HERE/"paired_outcomes.npz") as f:
        rows=f["rows"]
        col=dict(zip(f["columns"],rows.T))
    target=sigmoid(col["teacher"])
    # A positive difference means deleting C brought the prediction closer to the teacher.
    remove=100*(abs(sigmoid(col["corrupted"])-target)-abs(sigmoid(col["missing"])-target))
    grouped=[]
    for q,t in np.unique(rows[:,:2],axis=0):
        same=(col["q"]==q)&(col["t"]==t)
        reversed_pair=same&(col["signed_C"]<0)
        aligned=same&~reversed_pair
        if reversed_pair.any() and aligned.any():
            rev,other=remove[reversed_pair],remove[aligned]
            grouped.append((q,t,rev.mean(),other.mean(),rev.max(),other.min()))
    data=np.asarray(grouped)
    signs=(data[:,2]>0)&(data[:,3]<0)
    any_signs=(data[:,4]>0)&(data[:,5]<0)
    info=dict(analysis="post-hoc paired position check",eligible_positions=len(data),
              prompts=len(np.unique(data[:,0])),opposite_subgroup_means=int(signs.sum()),
              opposite_means_fraction=estimate(signs,data[:,0].astype(int),data[:,:2]),
              at_least_one_pair_each_direction=int(any_signs.sum()),
              prompts_with_opposite_means=len(np.unique(data[signs,0])),
              state_balanced_remove_effect_pp=data[:,2:4].mean(0).tolist())
    (HERE/"within_position.json").write_text(json.dumps(info,indent=2)+"\n")
if __name__=="__main__":
    main()
