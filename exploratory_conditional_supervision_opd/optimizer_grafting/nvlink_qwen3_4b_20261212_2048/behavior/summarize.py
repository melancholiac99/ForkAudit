"""Summarize the complete held-out probes with question-level paired intervals."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json

import numpy as np

ROOT=Path(__file__).resolve().parent
METHODS=("adam","graft","momentum")
METRICS=("stop","eos","submit","continuation","verify","search","content")
def read(name):
    return json.loads((ROOT/name).read_text())

def summarize(rows):
    rng=np.random.default_rng(42)
    by_metric={}
    for metric in METRICS:
        folds=[]
        probabilities=[]
        prob=lambda v: 1/(1+np.exp(-v)) if metric=="content" else np.exp(v)
        for fold in rows:
            acc=defaultdict(list)
            for r in fold["rows"]:
                if metric in r["base"]:
                    acc[r["qid"]].append([r[m][metric] for m in ("base", *METHODS)])
            assert acc
            values=np.array([np.mean(acc[q],axis=0) for q in sorted(acc)])
            samples=rng.integers(len(values),size=(10000,len(values)))
            folds.append((values,samples))
            probabilities.append(np.mean([prob(np.asarray(acc[q])).mean(0) for q in sorted(acc)], axis=0))
        assert np.isfinite(np.concatenate([x for x,_ in folds])).all()
        means=np.mean([values.mean(0) for values,_ in folds],axis=0)
        boot=np.mean([values[samples].mean(1) for values,samples in folds],axis=0)
        def estimate(a,b):
            diff=boot[:,a]-boot[:,b]
            return dict(delta=float(means[a]-means[b]),ci95=np.quantile(diff,[.025,.975]).tolist())
        row=dict(questions=sum(len(v) for v,_ in folds),
                 base=float(means[0]),
                 updates={method:estimate(i,0) for i,method in enumerate(METHODS,1)},
                 paired={METHODS[j-1]+"_minus_"+METHODS[i-1]:estimate(j,i) for i,j in combinations(range(1,4),2)})
        row["mean_probability"]={method:float(value) for method,value in
                                 zip(("base",*METHODS),np.mean(probabilities,axis=0),strict=True)}
        by_metric[metric]=row
    return by_metric

def compare_on_shared_questions(folds):
    rng = np.random.default_rng(42)
    out = {}
    for control in ("adam", "graft"):
        per_fold = []
        bootstrap = []
        for fold in folds:
            groups = defaultdict(lambda: defaultdict(list))
            for row in fold["rows"]:
                for key in ("stop", "continuation", "content"):
                    if key in row["base"]:
                        groups[row["qid"]][key].append(row["momentum"][key] - row[control][key])
            keys=("stop", "continuation", "content")
            matrix=np.array([[np.mean(d[k]) for k in keys] for _, d in sorted(groups.items())
                             if set(keys) <= d.keys()])
            assert len(matrix)
            matrix[:,0] *= -1  # Positive means a stronger reduction in submitting.
            matrix=np.column_stack((matrix, matrix[:,0]-matrix[:,2], matrix[:,1]-matrix[:,2]))
            per_fold.append(matrix)
            bootstrap.append(matrix[rng.integers(len(matrix),size=(10000,len(matrix)))].mean(1))
        avg=np.mean([m.mean(0) for m in per_fold],axis=0)
        draws=np.mean(bootstrap,axis=0)
        keys=("reduce_stop", "continue", "content", "reduce_stop_minus_content", "continue_minus_content")
        out[control] = dict(questions=sum(len(m) for m in per_fold), metrics={
            k:dict(delta=float(avg[i]),ci95=np.quantile(draws[:,i],[.025,.975]).tolist())
            for i,k in enumerate(keys)})
    return out

def main():
    folds=[read(f"fold{f}.json") for f in (0,1)]
    assert folds[0]["probes_sha256"]==folds[1]["probes_sha256"]
    for i,fold in enumerate(folds):
        held={r["qid"] for r in fold["rows"]}
        assert len(held)==16 and not (held & set(fold["source_questions"]))
        assert held==set(folds[1-i]["source_questions"])
    out=dict(results=summarize(folds),shared_questions=compare_on_shared_questions(folds),folds=[dict(id=f["fold"],moves=f["moves"],geometry=f["geometry"]) for f in folds])
    (ROOT/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    lines=["# Qwen3-4B Base 首步行为回放结果","",
           "变化单位为自然对数。三种更新使用同一源梯度和近似相等的实际 FP32 全局位移。"
           "按题平均后对两折等权。置信区间为折内按题配对重采样 10,000 次。","",
           "| 指标 | 题数 | AdamW Δ | Grafting Δ | Momentum Δ | Momentum − AdamW（95% 区间） | Momentum − Grafting（95% 区间） |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    names={"stop":"停止或提交","eos":"EOS","submit":"提交答案短语","continuation":"验算或重新搜索","verify":"验算","search":"重新搜索或换方法","content":"正确对错误续写对数赔率"}
    def interval(r):return f"{r['delta']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
    for key,r in out["results"].items():
        increases=[f"{r['updates'][m]['delta']:+.4f}" for m in METHODS]
        lines.append(f"| {names[key]} | {r['questions']} | {' | '.join(increases)} | {interval(r['paired']['momentum_minus_adam'])} | {interval(r['paired']['momentum_minus_graft'])} |")
    lines+=["", "## 共同有数学探针的题", "",
             "对同一组题做描述性比较。停止指标取反，如果正值表示 Momentum 抑制提交更强。跨指标差值按题配对。", "",
             "| Momentum 对照 | 题数 | 抑制提交 | 鼓励继续 | 正确续写 | 抑制提交减正确续写 | 继续减正确续写 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for control,r in out["shared_questions"].items():
        lines.append(f"| {control} | {r['questions']} | " + " | ".join(interval(v) for v in r["metrics"].values()) + " |")
    lines+=["","## 实际位移及留出梯度余弦","",
            "| 折 | 方向 | 实际位移 | 停止或提交 | 验算或重新搜索 | 正确相对错误 |",
            "|---:|---|---:|---:|---:|---:|"]
    for fold in out["folds"]:
        for m in METHODS:
            cos=[f"{fold['geometry'][k][m]['cosine']:+.6f}" for k in ("stop","continuation","content")]
            lines.append(f"| {fold['id']} | {m} | {fold['moves'][m]:.9f} | {' | '.join(cos)} |")
    lines+=["","行为概率仅覆盖冻结的候选短语和 EOS。内容测量使用 13 道题的可验算等式，其题目覆盖与行为面板不同。"
            "有限步实测为主要结果，余弦和一阶导数用于对照。正余弦表示更新方向增加该指标。","",
            "[协议和候选构造](PLAN.md)"]
    (ROOT/"REPORT.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":
    main()
