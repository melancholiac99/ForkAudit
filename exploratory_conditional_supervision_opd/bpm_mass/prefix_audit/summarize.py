import json
import statistics
from pathlib import Path

from mass_summary import report as mass_report, numerical_check
from panel import ARMS, HERE, MODELS, WORK, design, hash_ids, save

MED=statistics.median


def table(headers):
    return ['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']


def line(items):
    return '| '+' | '.join(map(str,items))+' |'


def percent(x):
    return f'{x:.1%}' if x>=.001 else f'{100*x:.2g}%'


def main():
    panel=design.read(HERE/'panel.json')
    census=design.read(HERE/'census.json')
    points=design.read(WORK/'points.json')
    assert len(points)==len(panel['sites'])
    rows=[]
    caches={m:design.read(WORK/'cuda'/(m+'.json')) for m in MODELS}
    for m,c in caches.items():
        assert c['model']==m and c['backend']=='cuda' and c['panel']==design.sha(WORK/'points.json')
        assert set(c['rows'])=={str(j) for j,r in enumerate(points) if m in r['models']}
    for i,(p,k) in enumerate(zip(points,panel['sites'],strict=True)):
        assert k['prefix_sha256']==hash_ids(p['prefix'])
        rows.append(dict(**k,pred={m:caches[m]['rows'][str(i)] for m in p['models']}))
    result=dict(rows=rows,source_hash=design.sha(WORK/'points.json'),
                checkpoint_hashes={a:caches[a]['weights_sha256'] for a in ARMS})
    save(HERE/'predictions.json',result)
    lines=['# 固定前缀上的停止与重复选择','',
       '对 Qwen3-8B → Phi-3.5-mini-instruct 的原始单种子 2048-token 贪心输出做事后诊断。下面的轨迹统计覆盖全部 468 题。概率探针用原生成的前缀进行一次前向计算，没有重新采样。学生各检查点使用相同的提示与输出 token，教师读取字节完全相同的回答文本并按自己的词表重新编码。','',
       '## 全部新增截断','']
    lines+=table(['组别','Base 正常停止、训练后触顶','与 Base 共同开头 token 数中位数','2048 内写出完整方框','检测到连续重复','首次重复前已有方框'])
    for a in ARMS:
        cs=census[a];h=panel['cohorts'][a]
        assert len(cs)==h['n']
        hit=[c for c in cs if c['repeat_start'] is not None]
        lines.append(line([a,len(cs),h['median_shared_output_tokens'],
                           sum(c['last_box'] is not None for c in cs),len(hit),
                           sum(c['boxed_before_repeat'] for c in hit)]))
    lines+=['','三组全部新增截断轨迹都在 Base 原来的停止位置之前就已与 Base 分歧。不同策略很容易在解题开头选用不同措辞，早分歧本身不能确定哪一步出了错。方框是格式标记，不保证答案正确。','',
            '## 把不同检查点放在完全相同的 Base 前缀上','',
            '失败组从三组都触顶、Base 自然停止且可提取答案的 21 题中按固定哈希取 8 题。对照组从四组都自然停止且 Base 可提取答案的 303 题中用同一规则取 8 题。分组依据是原始轨迹，探针分数未参与选题。停止概率为本词表所有生成停止 ID 的概率和；贪心停止表示概率最高的单个 token 属于停止集合。','']
    lines+=table(['题组','前缀位置','检查点','停止概率中位数','贪心停止 / 8','相对 Base 停止概率下降 / 8','逐题停止概率差中位数（百分点）'])
    for group in ['failure','control']:
        for site in ['base_box','base_stop']:
            sel=[r['pred'] for r in rows if r['group']==group and r['site']==site]
            assert len(sel)==8
            for m in MODELS:
                ds=[r[m]['stop']-r['Base']['stop'] for r in sel]
                lines.append(line([{'failure':'失败','control':'对照'}[group],{'base_box':'方框刚闭合','base_stop':'实际结束前'}[site],m,
                         percent(MED(r[m]['stop'] for r in sel)),sum(r[m]['top_is_stop'] for r in sel),
                         sum(d<0 for d in ds) if m in ARMS else '—',f'{100*MED(ds):+.3f}' if m in ARMS else '—']))
    same=sum(any(s['id']==r['id'] and s['site']=='base_stop' and s['end']==r['end'] for s in rows)
             for r in rows if r['site']=='base_box')
    lines+=['',f'16 题中有 {same} 题的方框闭合与实际结束前是同一前缀。其余题两者之间还有标点、空白或文字。教师词表不同，表中教师概率只对其原生停止事件做汇总。','',
            '## 训练后轨迹上的首次可识别重复','',
            '对 8 道失败题的 24 条原始轨迹，在前 2048 个 token 内寻找周期 1–96 的连续相同 token 块，要求至少三次完整拷贝并覆盖至少 48 个 token，取最早第二次拷贝开始处。检测使用后文以标注位置，模型只读取它之前的前缀。对每个命中，在同一前缀比较轨迹所属检查点、Base 和教师。','']
    lines+=table(['轨迹来源','命中 / 8','Base / 训练后 / 教师停止概率中位数','重复块首 token 概率中位数 Base → 训练后','逐例上升','Base / 训练后首选该 token','教师首选与随后文本字节前缀相容'])
    for a in ARMS:
        sel=[r['pred'] for r in rows if r['source']==a and r['site']=='repeat']
        assert len(sel)>0
        lines.append(line([a,len(sel),' / '.join(percent(MED(r[m]['stop'] for r in sel)) for m in ('Base',a,'Teacher')),
                        ' → '.join(percent(MED(r[m]['actual_probability'] for r in sel)) for m in ('Base',a)),
                        sum(r[a]['actual_probability']>r['Base']['actual_probability'] for r in sel),
                        ' / '.join(str(sum(r[m]['actual_is_top'] for r in sel)) for m in ('Base',a)),
                        sum(r['Teacher']['byte_compatible'] for r in sel)]))
    hits=[r for r in rows if r['site']=='repeat']
    nboxed=sum(c.get('boxed_before',False) for c in panel['cases'])
    lines+=['',f'{len(hits)} 个命中位置中有 {nboxed} 个已出现完整方框。该判据会漏掉改写、非连续重复和长周期循环，也可能捕捉数学上有意义的局部重复。首 token 概率只描述进入重复片段时的一步，不能当作整个循环的概率。教师比较的是原生首选 token 与实际随后文本的字节前缀相容性，不能直接作跨词表 token 排名。','',
            '## 原轨迹重放与复现','']
    for site in ['base_stop','repeat']:
        sel=[r for r in rows if r['site']==site]
        n=sum(r['pred'][r['source']]['actual_is_top'] for r in sel)
        lines.append(f"- {'Base 实际停止位置' if site=='base_stop' else '训练后模型评测轨迹的重复块起点'}：所属策略的 GPU 贪心重算与原 GPU 输出在 {n}/{len(sel)} 个位置选择了相同 token。")
    lines+=['',numerical_check(rows),'',*mass_report(),'','使用 HF BF16 的 GPU 前向，首批采用逐模块载入，恢复后在两张 A100 上分模型并行、整模型驻留显存；因后端和批次不同，相近分数可能与原 vLLM 贪心选择不同。训练检查点按归档 XOR 恢复并校验原评测的权重哈希。完整逐位置文件同时给出最高概率 token、最佳非停止 token、停止与继续的 logit 差。低停止概率或字节前缀相容均不能单独确定导致退化的训练项。','',
            '按 DECISIONS.md 的规则，依次执行 panel.py、census.py、mass_panel.py；对五个模型运行 score.py MODEL --backend cuda，再对 Base、Mass、Teacher 加 --mass-census 运行。CPU 交叉检查使用已发布 numerics.json 中的条目，可用 score.py MODEL --backend cpu 核验。summarize.py 汇总两块面板。使用父目录原有数据和 Python 环境。','',
            '[探针方案](DECISIONS.md) · [逐题位置](panel.json) · [完整失败队列](census.json) · [共同面板预测](predictions.json) · [64 题 Mass 预测](mass_predictions.json) · [前次停止监督审计](https://github.com/melancholiac99/ForkAudit/blob/24d61065032f1f8c7d9de8ce73773364e3221879/exploratory_conditional_supervision_opd/bpm_mass/stop_audit/REPORT.md)']
    (HERE/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
