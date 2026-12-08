"""Paired, question-level estimates for the length-matched aligned and mismatched spans."""
from collections import Counter
import json
import numpy as np

from common import ARMS,HERE,STORE,digest,save

LABELS=('Base',)+ARMS


def read(p):
    return json.loads(p.read_text())


def estimate(x):
    v=np.asarray(x,dtype=float)
    draws=np.random.default_rng(42).integers(len(v),size=(10000,len(v)))
    return dict(n=len(v),mean=v.mean(),ci=np.quantile(v[draws].mean(1),[.025,.975]).tolist())


def collect():
    gold=read(STORE/'gold_segments.json')
    assert digest(STORE/'gold_segments.json')==read(HERE/'gold_manifest.json')['gold_sha256']
    data={}
    for a in LABELS:
        folder=STORE/a
        receipt=read(folder/'gold_verified.json')
        assert receipt['gold_sha256']==digest(STORE/'gold_segments.json')
        assert receipt['scores_sha256']==digest(folder/'gold_scores.json')
        data[a]=read(folder/'gold_scores.json')
    ids=[r['id'] for r in gold]
    assert all([r['id'] for r in data[a]]==ids for a in LABELS)
    questions={}
    lengths={'aligned':[],'mismatch':[]}
    for i,r in enumerate(gold):
        spans=r['spans']; pairs=r['pairs']
        g={'aligned':[p[0] for p in pairs],'mismatch':[p[1] for p in pairs]}
        for key in ('aligned','mismatch'):
            lengths[key].extend((spans[j]['stop']-spans[j]['start'],spans[j]['bytes']) for j in g[key])
            g['all_'+key]=[j for j,s in enumerate(spans) if s['kind']==key]
        g['mild']=[j for j in g['mismatch'] if spans[j]['severity']<=.5]
        g['strong']=[j for j in g['mismatch'] if spans[j]['severity']>.5]
        obj={}
        for key,indices in g.items():
            if not indices:continue
            entry={}
            for a in LABELS:
                scores=np.array(data[a][i]['nll'])
                assert len(scores)==len(r['ids']) and np.isfinite(scores).all()
                vals=[-scores[spans[j]['start']:spans[j]['stop']].sum() for j in indices]
                entry[a]=dict(lp=np.mean(vals),per_token=np.mean([v/(spans[j]['stop']-spans[j]['start'])
                                                                for j,v in zip(indices,vals)]))
            obj[key]=entry
        questions[r['id']]=obj
    save(HERE/'per_question.json',questions)
    stats={}
    for k in ('aligned','mismatch','all_aligned','all_mismatch','mild','strong'):
        eligible=[v[k] for v in questions.values() if k in v]
        if not eligible:continue
        stats[k]={}
        for unit in ('lp','per_token'):
            v={a:np.array([r[a][unit] for r in eligible]) for a in LABELS}
            stats[k][unit]={'Direct_gain':estimate(v['Direct-1']-v['Base']),
                            'Functional_gain':estimate(v['Functional-1']-v['Base']),
                            'F_minus_D':estimate(v['Functional-1']-v['Direct-1'])}
    def advantage(v,k):
        return v[k]['Functional-1']['lp']-v[k]['Direct-1']['lp']
    stats['interaction']=estimate([advantage(v,'mismatch')-advantage(v,'aligned')
                                  for v in questions.values() if 'mismatch' in v and 'aligned' in v])
    dims={k:dict(n=len(v),student_tokens=np.mean(np.array(v)[:,0]),bytes=np.mean(np.array(v)[:,1]))
          for k,v in lengths.items()}
    return ids,stats,dims


def main():
    ids,stats,dims=collect()
    tasks={}
    files={}
    grader=None
    for arm in (*LABELS,'Phi'):
        folder=STORE/arm
        result=read(folder/'graded.json');rows=result['rows']
        outputs=read(folder/'generation.json')
        assert [r['id'] for r in outputs]==ids[:32]
        assert all(a['length']==b['length']==len(b['ids']) and 0<a['length']<=2048 for a,b in zip(rows,outputs))
        if grader is None:grader=result['grader_sha256']
        assert result['grader_sha256']==grader and [r['id'] for r in rows]==ids[:32]
        tasks[arm]=dict(correct=sum(r['correct'] for r in rows),missing=sum(not r['answer'] for r in rows),
                cap=sum(r['length']==2048 for r in rows),mean_length=np.mean([r['length'] for r in rows]),
                per_question=[r['correct'] for r in rows])
        for filename in (['gold_scores.json'] if arm!='Phi' else [])+['generation.json','graded.json']:
            files[f'{arm}/{filename}']=digest(folder/filename)
    raw={};training={}
    for a in ARMS:
        rec=read(HERE/(a+'.json'));folder=STORE/a
        assert rec['queries']==512 and digest(folder/'steps.json')==rec['raw_sha256']
        assert digest(folder/'model.safetensors')==rec['weight_sha256']
        rows=raw[a]=read(folder/'steps.json')
        assert [r['step'] for r in rows]==list(range(1,9))
        groups=Counter()
        for r in rows:
            assert r['queries']==len(r['details'])==64
            assert len({(d['prompt'],d['start'],d['stop']) for d in r['details']})==64
            for d in r['details']:
                assert d['log_q']<=1e-5 and abs(d['feedback']-(d['log_q']-d['log_p']))<2e-5
                assert len(d['ranks'])==d['stop']-d['start']
            groups.update(r['groups'])
        training[a]=dict(groups=dict(groups),credited_tokens=sum(r['credited_tokens'] for r in rows),
                         eligible_spans=sum(r['eligible_spans'] for r in rows),
                         rollout_tokens=sum(r['rollout_tokens'] for r in rows))
    d,f=[raw[a] for a in ARMS]
    assert [r['prompts'] for r in d]==[r['prompts'] for r in f]
    same=all(d[0][k]==f[0][k] for k in ['prompts','replies','details'])
    z=stats['mismatch']['per_token']['F_minus_D'];intx=stats['interaction']
    direct=z['mean']<=-.005 and z['ci'][1]<0 and tasks['Direct-1']['correct']>=tasks['Functional-1']['correct']
    fun=stats['mismatch']['lp']['F_minus_D']['ci'][0]>0 and intx['ci'][0]>0
    verdict='Direct 达到停止标准，结束当前 Functional-1 路线' if direct else ('Functional 对错位片段获得初步支持' if fun else '两种方法未按预设标准分出胜负，本轮结束')
    diff=estimate(np.array(tasks['Functional-1']['per_question'],dtype=float)-tasks['Direct-1']['per_question'])
    save(HERE/'results.json',dict(verdict=verdict,stats=stats,lengths=dims,tasks=tasks,task_difference=diff,
                                 training=training,first_step_identical=same,grader_sha256=grader,files=files))
    def fmt(v):
        return f"{v['mean']:+.5f} [{v['ci'][0]:+.5f}, {v['ci'][1]:+.5f}]"
    lines=['# 共同文本片段上的跨词表 OPD 对照','',f'**{verdict}。**','',
           '学生为 R1-Distill-Qwen-1.5B，教师为 Phi-3.5-mini-instruct。每组从 Base 独立进行 8 次全参数 AdamW 更新，'
           '使用 32 道 DAPO 题和 512 个共同片段分数。每个片段的反馈均匀分给实际生成的学生 token。','',
           '下表是正确解答片段相对 Base 的条件 log 概率改善，单位为 nats/片段，正值表示改善。每题等权，区间来自按题配对重抽样。','',
           '|片段|题数|Direct 改善 [95% CI]|Functional 改善 [95% CI]|Functional − Direct [95% CI]|',
           '|---|---:|---:|---:|---:|']
    for key in ('aligned','mismatch','mild','strong','all_aligned','all_mismatch'):
        if key not in stats:continue
        a=stats[key]['lp']
        label={'aligned':'长度匹配·一致','mismatch':'长度匹配·错位','mild':'匹配错位·轻','strong':'匹配错位·重','all_aligned':'全部一致','all_mismatch':'全部错位'}[key]
        lines.append(f"|{label}|{a['F_minus_D']['n']}|{fmt(a['Direct_gain'])}|{fmt(a['Functional_gain'])}|{fmt(a['F_minus_D'])}|")
    lines+=['',f"同题同学生 token 数的匹配共 {dims['aligned']['n']} 对，两层平均字节数分别为 "
            f"{dims['aligned']['bytes']:.2f}、{dims['mismatch']['bytes']:.2f}。错位减一致的 Functional 相对优势为 "
            f"{fmt(intx)} nats/片段。错位层长度归一化的差为 {fmt(z)} nats/学生 token。",'',
            '|模型|正确数 / 32|缺答数|平均生成长度|触及 2048 上限|','|---|---:|---:|---:|---:|']
    for a,t in tasks.items():lines.append(f"|{a}|{t['correct']}|{t['missing']}|{t['mean_length']:.1f}|{t['cap']}|")
    lines+=['',f"Functional 减 Direct 的正确率差为 {diff['mean']:+.1%}，95% 区间 [{diff['ci'][0]:+.1%}, {diff['ci'][1]:+.1%}]。"
            'Phi 使用自己的模板、词表与结束符，相同 token 上限对应的文字长度可不同。','',
            '|训练组|查询片段|其中一致|其中错位|获得分配的学生 token|','|---|---:|---:|---:|---:|']
    for a,t in training.items():lines.append(f"|{a}|512|{t['groups'].get('aligned',0)}|{t['groups'].get('mismatch',0)}|{t['credited_tokens']}|")
    lines+=['',f'首步的提示、回复、片段和反馈逐项相同：{same}。训练使用各自的 on-policy 回复。'
            '本轮覆盖一个种子和一对模型。统计区间只反映题目抽样。直接测量的是指定接口下的学习效果，'
            '片段真实边缘概率及其评分误差未知。固定分块、匹配和判定规则见 DECISIONS.md。']
    if not direct and not fun and intx['ci'][0]<=0<=intx['ci'][1]:
        lines[4:4]=[f"Functional 相对 Direct 的平均优势在边界一致时为 "
            f"{stats['aligned']['lp']['F_minus_D']['mean']:+.5f}，错位时为 "
            f"{stats['mismatch']['lp']['F_minus_D']['mean']:+.5f} nats/片段。"
            "两层的差中之差接近零，题级区间跨零，本轮未观察到错位越大、Functional 相对优势越大的证据。"
            "Direct 也未达到预设的明确占优阈值。本轮止于这两个训练组。",'']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n');print(verdict,flush=True)


if __name__=='__main__':main()
