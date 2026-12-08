"""Render a report from verified per-stage measurements and evaluation receipts."""
import json
import statistics

from runtime_common import HERE, ROOT, save, sha


def read(path):
    return json.loads(path.read_text())


def main():
    text = ['# 单候选教师监督下的偏好迁移','',
            'R1-Distill-Qwen-1.5B 与冻结 JustRL-1.5B。两组从 Base 独立 on-policy 训练 50 步，'
            '每个有效位置按学生 Top-16 条件概率查询一个候选。以下正式比较均取第 50 步。','',
            '## 冻结诊断','',
            '|检查点|位置数|μ 条件方差均值|β 条件方差均值|rollout 命中 Top-16|高置信位置绝对反馈 P99.9 / 最大值|',
            '|---|---:|---:|---:|---:|---:|']
    for stage in ('base','A25'):
        v=read(HERE/f'local_{stage}.json')
        mu,beta=v['mean_conditional_variance'].values()
        tail=v['tails']['top1_ge_095']['abs_d']
        text.append(f"|{stage}|{v['states']:,}|{mu:.4f}|{beta:.4f}|{v['rollout']['coverage']:.2%}|{tail['p999']:.2f} / {tail['max']:.2f}|")
    text += ['','四个配对种子下的相对 L2 梯度误差取算术平均。梯度范数取裁剪前；更新范数来自首个抽样种子、空初始矩的实际 AdamW 位移。','',
             '|批次|组|平均梯度范数|对 A 误差|对自身期望误差|AdamW 更新范数|',
             '|---|---|---:|---:|---:|---:|']
    for stage in ('base','A25'):
        v=read(HERE/f'frozen_{stage}.json')
        for arm,ref in [('Direct-1','A'),('Functional-1','F')]:
            rows=[r for r in v['gradients'] if r['label'].startswith(arm+'_')]
            assert len(rows)==4
            text.append(f"|{stage}|{arm}|{statistics.mean(r['norm'] for r in rows):.4f}|"
                        f"{statistics.mean(r['relative_error']['A'] for r in rows):.2%}|"
                        f"{statistics.mean(r['relative_error'][ref] for r in rows):.2%}|{rows[0]['actual_adamw_norm']:.5f}|")
    text+=['','一步更新后，以下数值为未查询对的 log-odds 均方误差下降量。每位置 105 对，近并列定义为初始赔率在 1.10:1 内。','',
           '|批次|组|全部|近并列|去温度全部|去温度近并列|','|---|---|---:|---:|---:|']
    for stage in ('base','A25'):
        for arm,v in read(HERE/f'frozen_{stage}.json')['unqueried'].items():
            text.append('|'+stage+'|'+arm+'|'+ '|'.join(f"{v[k]['mse_reduction']:.6f}" for k in
                        ('raw_all','raw_near_tie','adjusted_all','adjusted_near_tie'))+'|')
    panel=read(HERE/'panel_results.json')['tiers']
    labels=['A','F','Direct-1','Functional-1']
    text+=['','## 历史 5% 跨题反转面板','',
           '|子集|组|两处均向教师移动|去温度双向移动|跨题 MSE 下降|去温度 MSE 下降|','|---|---|---:|---:|---:|---:|']
    for tier,row in panel.items():
        for label in labels:
            v=row['arms'][label]
            text.append(f"|{tier} ({row['matches']})|{label}|{v['strict']['value']:.2%}|"
                        f"{v['adjusted_strict']['value']:.2%}|{v['raw_mse_reduction']['value']:.4f}|{v['adjusted_mse_reduction']['value']:.4f}|")
    v=panel['all']['arms']['Functional-1_minus_Direct-1']['strict']
    text+=['',f"Functional-1 减 Direct-1 的主面板配对差值为 {100*v['value']:+.2f} pp，"
           f"95% 题级区间 [{100*v['ci95'][0]:+.2f}, {100*v['ci95'][1]:+.2f}]。",'','## 长预算任务评测','',
           '|任务|模型|正确率|平均生成长度|缺答率|相对 A 的收益保留|相对 F 的收益保留|','|---|---|---:|---:|---:|---:|---:|']
    tasks=read(HERE/'task_results.json')
    for task in ('aime24','aime25','macro','math500'):
        for label in ['Base']+labels:
            v=tasks[task][label]
            ratios=[v.get('retention_vs_'+r,{}).get('ratio') for r in ('A','F')]
            text.append(f"|{task}|{label}|{v['accuracy']:.2%}|{v['length']:.1f}|{v['missing']:.2%}|"+
                        '|'.join('—' if x is None else f'{x:.1%}' for x in ratios)+'|')
    for task in ('macro','math500'):
        v=tasks[task]['Functional-1_minus_Direct-1']
        text+=['',f"{task} 的配对差值为 {v['value_pp']:+.2f} pp，95% 区间 [{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}]。"]
    text+=['','区间覆盖题目重抽样。两个训练组各运行一个训练种子。各位置的精确枚举、抽样秩计数和支持内 rollout 替代结果见 local 文件，'
           '各抽样种子的梯度和范数见 frozen 文件；模型参数、原始轨迹保存在运行主机。']
    (HERE/'REPORT.md').write_text('\n'.join(text)+'\n')
    archive_training()


def archive_training():
    manifest={}
    for arm in ('Direct-1','Functional-1'):
        for name in ('verified.json','argv.json','inputs.json','driver.jsonl','export.json'):
            src=ROOT/arm/name
            dest=HERE/'logs'/arm/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            if name=='driver.jsonl':
                rows=[json.loads(line) for line in src.read_text().splitlines()]
                assert [r['step'] for r in rows]==list(range(1,51))
                save(dest.with_suffix('.json'),[{**{'step':r['step']},**{k:r['data'][k] for k in
                     ('sparse/queried_positions','selfrl/response_tokens','actor/grad_norm','selfrl/parameter_move_l2')}} for r in rows])
            else:
                dest.write_bytes(src.read_bytes())
            manifest[str(src)]=sha(src)
    save(HERE/'run_hashes.json',manifest)


if __name__=='__main__':
    main()
