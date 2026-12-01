"""Evaluate the fixed formula on new checkpoints; no estimation of slope or intercept."""
import hashlib
import json
import subprocess

import numpy as np
from scipy.stats import spearmanr
from probe import CACHE,HERE,MODELS,N,ROOT,source,model_paths

INTERCEPT=48.458
SLOPE=.0006781


def truth(name):
    folder=ROOT/'run/evaluation'/name/'aime24'
    receipt=source.read(folder/'1001.receipt.json')
    archive=folder/'1001.json'
    assert source.sha(archive)==receipt['sha256']
    data=source.read(archive)
    assert data['seed']==1001 and data['val_n']==12 and len(data['results'])==30
    scores={}
    for question in data['results']:
        key=hashlib.sha256(question['problem'].encode()).hexdigest()
        answers=question['generations']
        assert len(answers)==12 and key not in scores
        scores[key]=100*np.mean([r['correct'] for r in answers])
    assert np.isclose(np.mean(list(scores.values())),receipt['rate'])
    return scores,receipt


def make_row(u,g,accuracy):
    diff=g-u
    pred=INTERCEPT+SLOPE*diff
    return dict(G_U=u,G_G=g,difference=diff,D_mean=diff/N,predicted_pct=pred,
                observed_pct=accuracy,error_pp=pred-accuracy)


def main():
    files=sorted(CACHE.glob('[0-9]*.npz'),key=lambda p:int(p.stem))
    assert len(files)==1500
    vals=[];counts=[]
    for p in files:
        with np.load(p) as z:
            vals.append(z['sums']);counts.append(int(z['count']))
    assert sum(counts)==N
    vals=np.stack(vals);tasks=np.array([int(p.stem) for p in files])
    with np.load(HERE.parent/'repulsion_probe/per_question.npz') as prev:
        assert np.array_equal(tasks,prev['task'])
        pos_i=list(prev['metrics']).index('positions')
        assert np.array_equal(counts,prev['totals'][:,0,0,pos_i])
    np.savez_compressed(HERE/'per_question.npz',tasks=tasks,counts=counts,models=MODELS,components=['G_U','G_G'],sums=vals)
    totals=vals.sum(0)
    old=source.read(HERE.parent/'repulsion_probe/results.json')
    calibration={}
    for name,step in [('B','0'),('R@100','100'),('R-extension@200','200')]:
        a=old[step]['all'];scores,_=truth(name)
        calibration[name]=make_row(a['U_l1'],a['G_l1'],np.mean(list(scores.values())))
    rows={};questions={};receipts={}
    for j,m in enumerate(MODELS):
        model_paths(m)
        questions[m],receipts[m]=truth(m)
        rows[m]=make_row(*totals[j],np.mean(list(questions[m].values())))
    actual=np.array([r['observed_pct'] for r in rows.values()])
    predicted=np.array([r['predicted_pct'] for r in rows.values()])
    error=predicted-actual
    constant=np.mean([r['observed_pct'] for r in calibration.values()])
    metrics=dict(mae_pp=np.abs(error).mean(),rmse_pp=np.sqrt(np.mean(error**2)),
                 r2_predictive=1-np.sum(error**2)/np.sum((actual-actual.mean())**2),
                 pearson=np.corrcoef(actual,predicted)[0,1],spearman=spearmanr(actual,predicted).statistic,
                 calibration_mean_pct=constant,constant_mae_pp=np.abs(actual-constant).mean(),
                 constant_rmse_pp=np.sqrt(np.mean((actual-constant)**2)))
    f,s='R-Finite@200','R-switch@200'
    keys=sorted(questions[f]);assert set(keys)==set(questions[s])
    diff=np.array([questions[f][k]-questions[s][k] for k in keys])
    idx=np.random.default_rng(20261124).integers(0,30,(10000,30))
    pair=dict(predicted_pp=rows[f]['predicted_pct']-rows[s]['predicted_pct'],observed_pp=diff.mean(),
              observed_ci95_pp=np.percentile(diff[idx].mean(1),[2.5,97.5]).tolist())
    out=dict(formula=dict(intercept=INTERCEPT,slope=SLOPE,input='sum over fixed positions'),positions=N,
             calibration=calibration,validation=rows,metrics=metrics,finite_minus_switch=pair,receipts=receipts)
    (HERE/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    text=['# 净排斥指标的跨检查点验证','',f'固定公式 Acc(%) = {INTERCEPT} + {SLOPE} × (G_G − G_U)。输入是 {N:,} 个位置的 L1 总量之差。','',
          '|模型|G_U|G_G|G_G−G_U|预测准确率|实测准确率|预测−实测（百分点）|','|---|---:|---:|---:|---:|---:|---:|']
    for m,r in rows.items():
        text.append(f"|{m}|{r['G_U']:,.1f}|{r['G_G']:,.1f}|{r['difference']:+,.1f}|{r['predicted_pct']:.2f}%|{r['observed_pct']:.2f}%|{r['error_pp']:+.2f}|")
    text+=['',f"七点 MAE {metrics['mae_pp']:.2f} pp、RMSE {metrics['rmse_pp']:.2f} pp、预测 R² {metrics['r2_predictive']:.3f}。Pearson {metrics['pearson']:.3f}，Spearman {metrics['spearman']:.3f}。三点均值常数预测（{constant:.2f}%）的 MAE {metrics['constant_mae_pp']:.2f} pp，RMSE {metrics['constant_rmse_pp']:.2f} pp。",
           f"Finite − switch：预测 {pair['predicted_pp']:+.2f} pp，实测 {pair['observed_pp']:+.2f} pp，题级配对 95% 区间 [{pair['observed_ci95_pp'][0]:+.2f}, {pair['observed_ci95_pp'][1]:+.2f}] pp。",
           '', '使用原特权老师缓存、各状态的当前学生分布和动态 A，所有检查点均按原 R 口径测量。七个模型共享 30 道评测题；选择指标时已见初始三点，并已知新增模型成绩。预测 R² 直接比较锁定预测的残差平方和与七点实测离均差平方和，可为负。相关性不等于预测校准，也不能确定因果。']
    (HERE/'REPORT.md').write_text('\n'.join(text)+'\n')
    subprocess.run(['git','add','per_question.npz','results.json','REPORT.md'],cwd=HERE,check=True)
    subprocess.run(['git','-c','user.name=ForkAudit','-c','user.email=forkaudit@localhost','commit','-m','Report seven-checkpoint validation of the frozen net repulsion predictor'],cwd=HERE,check=True)
    print('\n'.join(text),flush=True)

if __name__=='__main__':main()
