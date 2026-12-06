"""Collect verified training receipts, paired evaluation and resource summaries."""
import gzip
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path('/mnt/data3/ForkAudit/fork-branched-opd/conditional-supervision')


def archive():
    results = json.loads((ROOT/'final.json').read_text())
    report = (HERE/'REPORT.md').read_text().split('\n## 长评测')[0]
    report += '\n## 长评测\n\n| 组别 | AIME24 | AIME25 | AIME 宏平均 | MATH500 | 平均长度（24 / 25 / MATH） |\n|---|---:|---:|---:|---:|---|\n'
    for arm in ('B0','A','B','C','D'):
        stats = [results[t]['models'][arm] for t in ('aime24','aime25','math500')]
        acc = [100*s['accuracy'] for s in stats]
        lengths = ' / '.join(str(round(s['mean_tokens'])) for s in stats)
        report += f'| {arm} | {acc[0]:.2f}% | {acc[1]:.2f}% | {(acc[0]+acc[1])/2:.2f}% | {acc[2]:.2f}% | {lengths} |\n'
    for task in ('two_aime_macro','math500'):
        report += f'\n### {task}\n\n'
        pairs = results[task] if task=='two_aime_macro' else results[task]['paired']
        for arm in ('B','C','D'):
            pair = pairs[f'{arm}-A']
            lo,hi = pair['ci']
            retained=results['retained_gain'][task][arm]
            report += f"- {arm} 相对 A 的差值为 {pair['pp']:+.2f} 个百分点，配对 95% 区间 [{lo:.2f}, {hi:.2f}]，收益保留比例 {100*retained:.1f}%。\n"
    report += '\n## 训练资源与在线监督\n\n| 组别 | 有效位置 | 事件 KL 恢复 | 加权反馈相对 RMSE | 优化步耗时合计（秒） | GPU 峰值（GiB） |\n|---|---:|---:|---:|---:|---:|\n'
    for arm in ('B','C','D'):
        root=ROOT/arm/'formal'
        steps=[json.loads(x)['data'] for x in (root/'training_log.jsonl').read_text().splitlines()]
        signals=[json.loads(x) for x in (root/'feedback.jsonl').read_text().splitlines()]
        n=sum(x['states'] for x in signals)
        recovery=1-sum(x['states']*x['fit_kl'] for x in signals)/sum(x['states']*x['base_kl'] for x in signals)
        rmse=sum(x['relative_weighted_rmse'] for x in signals)/len(signals)
        wall=sum(x['timing_s/step'] for x in steps)
        peak=max(x['selfrl/peak_allocated_bytes'] for x in steps)/2**30
        report+=f'| {arm} | {n:,} | {100*recovery:.2f}% | {rmse:.3f} | {wall:.1f} | {peak:.2f} |\n'
        results.setdefault('training',{})[arm]=dict(tokens=n,recovery=recovery,mean_step_relative_weighted_rmse=rmse,
            step_wall_seconds=wall, allocated_gpu_hours_during_steps=4*wall/3600,peak_gib=peak)
        for stage in ('smoke','formal'):
            src=ROOT/arm/stage
            out=HERE/'logs'/arm/stage
            out.mkdir(parents=True,exist_ok=True)
            for f in ('argv.json','sources.json','training_log.jsonl','feedback.jsonl','verified.json'):
                shutil.copy2(src/f,out/f)
    per_question=[]
    short=ROOT.parent/'short-prefix-opd'
    for arm, location, label in [('B0',short,'B0'),('A',short,'short50')]+[(x,ROOT,x) for x in ('B','C','D')]:
        for task in ('aime24','aime25','math500'):
            scores={}
            for path in sorted((location/'evaluation'/label/task).glob('*.jsonl.gz')):
                with gzip.open(path,'rt') as stream:
                    for line in stream:
                        row=json.loads(line)
                        stats=scores.setdefault(row['question'],[0,0,0])
                        stats[0]+=1
                        stats[1]+=int(row['correct'])
                        stats[2]+=row['length']
            per_question.extend(dict(model=arm,task=task,question=q,n=n,correct=c,tokens=t)
                                for q,(n,c,t) in sorted(scores.items()))
    (HERE/'per_question.json').write_text(json.dumps(per_question,separators=(',',':'))+'\n')
    paths = sorted((ROOT/'evaluation').glob('*/*/*.receipt.json'))
    results['receipts'] = {str(f.relative_to(ROOT)):json.loads(f.read_text()) for f in paths}
    (HERE/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    (HERE/'REPORT.md').write_text(report+'\n'+(HERE/'conclusions.md').read_text())


if __name__=='__main__':
    archive()
