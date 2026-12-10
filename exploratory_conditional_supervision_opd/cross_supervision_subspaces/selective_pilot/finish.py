"""Re-grade generated tokens and aggregate paired wins on the frozen IDs."""
import gzip,json,math,sys
from pathlib import Path
import numpy as np
from calibrate_selective import ARMS,HERE
sys.path.insert(0,str(HERE.parent/'long_budget'))
from run import BASE,AutoTokenizer,graders,questions,INSTRUCTION

def main():
    ids=json.loads((HERE/'manifest.json').read_text())['ids']
    tok=AutoTokenizer.from_pretrained(BASE);extract,grade=graders();qs=questions('math500')
    draws=np.random.default_rng(42).integers(0,32,(10000,32))
    labels={};out={'arms':{},'contrasts':{}}
    archive=HERE/'archive';archive.mkdir(exist_ok=True)
    report=['# 选择性谱调节：32 题探索性配对筛查','','固定 196 个 Transformer 矩阵的 A 秩 16 方向，保持各矩阵范数。四种干预使用相同逐矩阵位移；词嵌入和输出头保留 A 秩 16。G 使用 A 的局部轴。单题单次 FP32 贪心生成，16384 token 上限。题单排除了本分支此前 96 道 MATH500 题。','','| 组 | 正确 /32 | 缺答 | 触顶 |','|---|---:|---:|---:|']
    for a in ARMS:
        records=[]
        for i in ids:
            r=json.loads(gzip.decompress((HERE/'rows'/f'{a}-{i}.json.gz').read_bytes()))
            assert (r['arm'],r['id'])==(a,i) and 0<len(r['tokens'])<=16384
            assert r['stopped'] or len(r['tokens'])==16384
            assert r['prompt']==tok.apply_chat_template([dict(role='user',content=qs[i]['problem']+'\n\n'+INSTRUCTION)],add_generation_prompt=True)
            ans=extract(tok.decode(r['tokens'],skip_special_tokens=True))
            assert ans==r['answer'] and bool(ans and grade(ans,str(qs[i]['answer'])))==r['correct']
            records.append(r)
        for k in range(4):
            raw=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records[8*k:8*k+8])
            (archive/f'{a}-{k}.jsonl.gz').write_bytes(gzip.compress(raw.encode(),mtime=0))
        y=np.array([int(r['correct']) for r in records]);labels[a]=y
        out['arms'][a]=dict(correct=int(y.sum()),missing=sum(not r['answer'] for r in records),capped=sum(not r['stopped'] for r in records))
        report.append('| '+a+' | '+' | '.join(str(i) for i in out['arms'][a].values())+' |')
    report+=['','| 配对比较 | 仅前者正确 / 仅后者正确 | 正确率差及 95% 配对区间，百分点 |','|---|---|---|']
    for a in ['g_positive','g_negative']:
        for b in ['original','a_only','g_shuffle']+(['g_negative'] if a=='g_positive' else []):
            d=labels[a]-labels[b];wins=[i for i,z in zip(ids,d) if z==1]; losses=[i for i,z in zip(ids,d) if z==-1]
            ci=np.quantile(d[draws].mean(1),[.025,.975]);out['contrasts'][a+'-'+b]=dict(wins=wins,losses=losses,delta=float(d.mean()),ci=ci.tolist())
            report.append(f'| {a} 减 {b} | {len(wins)} / {len(losses)} | {d.mean()*100:+.2f} [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] |')
    report+=['','区间按题目重采样，未校正多重比较。两种符号均为探索性，若按结果挑选符号须在独立题集确认。shuffle 使用正向得分的置换，无法单独归因负向效应；本实验也不能区分 G 的确定性分量和随机分量。没有训练在线优化器。配置、逐矩阵检查、题单与原始评分在同目录。']
    (HERE/'results.json').write_text(json.dumps(out,indent=2))
    (HERE/'REPORT.md').write_text('\n'.join(report)+'\n')
if __name__=='__main__':main()
