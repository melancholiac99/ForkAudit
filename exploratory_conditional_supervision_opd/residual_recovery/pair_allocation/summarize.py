import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from design import ARMS,FEATURES,SEED,fit,gaps,panel
from select_policy import HERE,STORE,calibration,data_split,dump,public

def bootstrap(x,folds):
    x=np.asarray(x)
    assert x.shape==(2,28)
    rng=np.random.default_rng(SEED)
    draw=np.mean([value[rng.integers(0,len(value),(10000,len(value)))].mean(1) for value in x],0)
    return dict(mean=float(x.mean()),fold=x.mean(1).tolist(),ci95=np.quantile(draw,[.025,.975]).tolist(),
                positive_prompts=int((x>0).sum()),negative_prompts=int((x<0).sum()),ties=int((x==0).sum()))

def main():
    donors,folds=data_split()
    receipt=json.loads((HERE/"locked_choices.json").read_text())
    locked=HERE/"deployable_choices.json"
    assert hashlib.sha256(locked.read_bytes()).hexdigest()==receipt["deployable_file_sha256"]
    sealed=json.loads(locked.read_text())["choices"]
    rows=[]; audit=[]; panel_rows=[]; direct={}; features_out=[]
    for f,qs in enumerate(folds):
        train=folds[1-f]
        groups=[g for q in train for g in calibration(q,train)]
        beta={arm:fit(groups,n) for arm,n in FEATURES.items()}
        for q in qs:
            pub=STORE/f"public{q}.npz"
            with np.load(pub) as pf:
                grid=pf["grid"]; base=pf["base"]; xs=pf["features"]; decision=pf["decision"];keys=pf["keys"]
            with np.load(STORE/f"single{q}.npz") as single:
                bg=single["bg"];teacher=single["teacher"]; ix=single["idx"]; y=single["y"]
            with np.load(STORE/f"joint{q}.npz") as joint:
                all_z=joint["z"]
                assert np.array_equal(joint["arms"],ARMS)
            choices=receipt["choices"][str(q)]
            initial=gaps(bg,teacher,keys)
            off=[s for s in np.unique(keys[:,0]) if s not in decision]
            assert set(ix)==set(np.flatnonzero(np.isin(keys[:,0],decision)))
            for arm,n in FEATURES.items():
                for pos,chosen in zip(decision,choices[arm],strict=True):
                    idx=np.flatnonzero(keys[:,0]==pos)
                    assert chosen==idx[(xs[idx,:n]@beta[arm]).argmax()]
            for (index,v) in zip(ix,y,strict=True):
                s,i,j=keys[index]
                audit.append([f,q,index,grid[s],i,j,v])
                features_out.append(xs[index])
            d_all=[]
            for name,z in zip(ARMS,all_z,strict=True):
                chosen=choices[name]
                if name!="Oracle":
                    assert chosen==sealed[str(q)][name]
                errors=gaps(z,teacher,keys)
                improvement=initial-errors
                d_all.append(improvement)
                m=panel(improvement,keys,decision)
                rows.append(dict(fold=f,q=q,arm=name,panel=m,off=panel(improvement,keys,off) if off else None,
                      selected=float(improvement[chosen].mean()),initial=panel(initial,keys,decision),
                      after=panel(errors,keys,decision),single=float(np.mean([y[np.where(ix==i)[0][0]] for i in chosen]))))
            for idx,(s,i,j) in enumerate(keys):
                panel_rows.append([f,q,grid[s],i,j,s in decision,initial[idx],*[a[idx] for a in d_all]])
            for n,a in enumerate(ARMS):
                for m,b in enumerate(ARMS[:n]):
                    if choices[a]==choices[b]:
                        assert np.array_equal(all_z[n],all_z[m])
            if q in (folds[0][0],folds[1][0]):
                v=np.load(STORE/f"direct{q}.npz")["z"]
                e=[]
                for s,z in zip(v,all_z):
                    e.append(abs(panel(gaps(s,teacher,keys)-gaps(z,teacher,keys),keys,decision)))
                direct[q]=max(e)
                assert max(e)<.002
    def values(arm,col):
        return np.array([[next(v[col] for v in rows if v["q"]==q and v["arm"]==arm) for q in qs] for qs in folds])
    summaries={a:{k:bootstrap(values(a,k),folds) for k in ("panel","off","selected","single","initial","after")} for a in ARMS}
    contrasts={}
    for a,b in [("Contextual","Cheap"),("Contextual","Probability"),("Cheap","Probability"),
                ("Probability","Random"),("Cheap","Random"),("Oracle","Cheap"),("Oracle","Random")]:
        match=np.array([np.array(receipt["choices"][str(q)][a])==receipt["choices"][str(q)][b] for qs in folds for q in qs])
        contrasts[a+"-"+b]={k:bootstrap(values(a,k)-values(b,k),folds) for k in ("panel","off","selected","single")}
        contrasts[a+"-"+b].update(same_position_selections=int(match.sum()),both_choices_same=int(match.all(1).sum()))
    singles=np.asarray(audit)
    # Every single repair was measured; uniform single-query expectation is exact.
    random_single=[]
    for qs in folds:
        row=[]
        for q in qs:
            qrows=singles[singles[:,1]==q]
            row.append(np.mean([qrows[qrows[:,3]==t,-1].mean() for t in np.unique(qrows[:,3])]))
        random_single.append(row)
    random_single=np.asarray(random_single)
    single_room=bootstrap(values("Oracle","single")-random_single,folds)
    diff=contrasts["Contextual-Cheap"]["panel"]
    passing=bool(min(diff["fold"])>0 and diff["ci95"][0]>0 and min(contrasts["Contextual-Probability"]["panel"]["fold"])>0)
    with (HERE/"prompt_results.csv").open("w") as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
    np.savez_compressed(HERE/"audit.npz",single=np.array(audit),single_columns=np.array("fold q key_index t i j single_panel_gain_pp".split()),
        features=np.array(features_out),panel=np.array(panel_rows),
        panel_columns=np.array(["fold","q","t","i","j","decision","bg_gap_pp",*ARMS]))
    source=HERE.parent/"c_training_sources"
    sys.path.insert(0,str(source))
    from data import BATCH,SCORES
    upstream=json.loads((source/"inputs.json").read_text())
    capture={name:hashlib.sha256((BATCH/name).read_bytes()).hexdigest() for name in upstream["capture"]}
    score_sha=hashlib.sha256(SCORES.read_bytes()).hexdigest()
    assert capture==upstream["capture"] and score_sha==upstream["scores"]
    res=dict(frozen_capture=capture,teacher_score_archive=score_sha,seed=SEED,donors=donors,folds=folds,positions=112,pairs=len(audit),test_prompts=56,
             all_grid_pair_readouts=len(panel_rows),worker_receipts={p.stem:json.loads(p.read_text()) for p in sorted(STORE.glob("*-worker*.json"))},
             direction="positive numbers are reductions in absolute conditional probability gap (pp)",
             summaries=summaries,contrasts=contrasts,oracle_minus_uniform_single_pp=single_room,pass_gate=passing,dense_replay_max_panel_error_pp=direct,
             source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [source/"inputs.json",source/"engine.py",source/"data.py",source/"environment.json"]},
             parent_commit="eeaeb3a9b0d0768d19c822edc9646a268949d4af")
    dump(HERE/"results.json",res)
    report(res)

def fmt(v):
    lo,hi=v["ci95"]
    return f'{v["mean"]:+.4f} [{lo:+.4f}, {hi:+.4f}]'

def report(r):
    lines=["# Does donor learning help allocate exact pair repairs?","",
        f'Frozen R1-Distill Base and JustRL, common C8 approximation. Eight disjoint donor trajectories, {r["test_prompts"]} cross-fitted target prompts, {r["positions"]} teacher-blind choice positions, {r["pairs"]} exhaustively measured single repairs. Every policy buys two exact margins per target response and uses a real joint AdamW update from the same initial state.',
        "","## Common-panel outcome","",
        "All estimates are decreases in the absolute gap to the teacher’s two-candidate conditional probability, in percentage points. Each decision position and prompt has equal weight. Intervals are paired prompt resamples stratified by test fold and conditional on the shared donor set and trained selectors.","",
        "| Policy | Common panel, pp (95% CI) | Fold 0 | Fold 1 | Its selected pairs, pp | Other grid positions, pp |",
        "|---|---:|---:|---:|---:|---:|"]
    for a,v in r["summaries"].items():
        lo,hi=v["panel"]["fold"]
        lines.append(f'| {a} | {fmt(v["panel"])} | {lo:+.4f} | {hi:+.4f} | {v["selected"]["mean"]:+.4f} | {v["off"]["mean"]:+.4f} |')
    lines.extend(["","| Paired contrast | Common panel, pp (95% CI) | Fold 0 | Fold 1 | Identical choices out of 112 |",
                  "|---|---:|---:|---:|---:|"])
    for name,d in r["contrasts"].items():
        lo,hi=d["panel"]["fold"]
        lines.append(f'| {name} | {fmt(d["panel"])} | {lo:+.4f} | {hi:+.4f} | {d["same_position_selections"]} |')
    lines.extend(["","For isolated single repairs, the measured oracle minus the exact uniform mean over eligible choices was "+fmt(r["oracle_minus_uniform_single_pp"])+" pp on the common panel. This separate diagnostic uses all 639 measured labels. The joint Random policy in the main table uses one preregistered allocation.",""])
    c=r["contrasts"]["Contextual-Cheap"]["panel"]
    decision=("The preregistered progression criterion was met." if r["pass_gate"] else
              "The preregistered progression criterion was not met. Stop this selector without tuning or starting training.")
    lines.extend(["","## Decision","",decision,
        "",f'Against Cheap, Contextual helped {c["positive_prompts"]} prompts, hurt {c["negative_prompts"]} and tied {c["ties"]}. The selected-pair column changes its evaluation population with each policy. The common panel includes collateral effects on the other candidates. Oracle ranks single interventions using actual outcomes and then measures their joint effect; it need not maximize the joint outcome.',
        "","## Execution and scope","",
        "Selection uses student-ranked candidate identities, probabilities and features nested across policies. Cheap already sees the available C reconstruction. Contextual adds the donor-only AdamW margin movement and its interaction with C; historical exact target teacher odds are excluded from its input. Each fit uses labels only from the opposite prompt fold. Every deployable selection was serialized and hashed before oracle choices and the joint interventions. The offline oracle-label pass enumerates every candidate, including held-out candidates; the selector has access only to its calibration labels. Test labels are used for retrospective validation.",
        "",f'The independent dense-advantage replay on one prespecified prompt per fold agreed to a maximum common-panel error of {max(r["dense_replay_max_panel_error_pp"].values()):.6g} pp. The same repaired pairs selected by two policies produced identical logits. Worker occupancy summed over all measurement phases: {sum(x["seconds"] for x in r["worker_receipts"].values())/3600:.2f} GPU-hours on four A800 GPUs; maximum allocated memory {max(x["peak_bytes"] for x in r["worker_receipts"].values())/1024**3:.2f} GiB. The reference implementation repeats the same donor gradient on workers for convenience. Acquiring the contextual feature requires a shared donor update and a scoring pass on the target prefixes.',
        "","This compares a fixed linear ranking rule, an eight-trajectory donor update, one initial model and two repairs per target. Weights start anew for every measurement. C8 carries teacher information in every arm, and sparse transmitted exact margins still use a dense teacher in this backend. Task accuracy, wall-clock training savings and the effects of deleting supervision at scale remain unmeasured.",
        "","## Reproduction","",
        "Run the local unittest suite and bash run.sh with the upstream c_training_sources model and frozen capture. deployable_choices.json contains out-of-fold picks and coefficients; locked_choices.json binds them by SHA-256 and adds the oracle. audit.npz stores all single-repair labels/features and the common grid panel's before/after improvement per policy. Row IDs orient each pair by zero-based student rank. prompt_results.csv and results.json reproduce all paired estimates. Source environment, prompt hashes, score hashes and reduction fingerprints are in the upstream inputs and environment manifests."])
    (HERE/"REPORT.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__":
    main()
