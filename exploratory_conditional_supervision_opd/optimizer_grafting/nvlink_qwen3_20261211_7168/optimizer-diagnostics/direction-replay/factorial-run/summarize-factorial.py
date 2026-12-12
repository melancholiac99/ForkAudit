"""Verify the exact factorial run and render the report from per-question results."""

import hashlib
import json
import math
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'factorial-results'
RUN = ROOT.parents[2]
METHODS = ('sgd', 'momentum', 'precond_grad', 'adam')
ANCHORS = (('adam',10), ('graft',10), ('adam',25), ('graft',25))
LABELS = {'adam':'AdamW', 'graft':'Grafting'}
CONTRASTS = {
    'momentum_without_preconditioning': '动量效应，无预条件（M − S）',
    'momentum_with_preconditioning': '动量效应，有预条件（A − P）',
    'remove_preconditioning_without_momentum': '去预条件，无动量（S − P）',
    'remove_preconditioning_with_momentum': '去预条件，有动量（M − A）',
    'interaction': '交互项（M − S）−（A − P）',
}
SOURCE_COMMIT = '2451621d7512e3c17c4faa740045a36eabba951a'
SCRIPT_SHA = 'ddb66b62634ef57dd2a3f83a6931f082accd9335'


def read(path):
    return json.loads(path.read_text())


def write(path, text):
    tmp = path.with_suffix('.writing')
    tmp.write_text(text)
    tmp.replace(path)


def controls(record):
    folds = record['folds']
    radius = max(f['max_adaptive_radius_gap'] for f in folds)
    tensor = max(d['max_tensor_adaptive_norm_error'] for f in folds for d in f['diagnostics'].values())
    error = {m:max(f['historical_control_max_per_token_error'][m] for f in folds)
             for m in ('adam','momentum')}
    assert radius < 2e-6 and tensor < 2e-6 and max(error.values()) <= 2e-5
    assert all(0 < d['move'] and -1 <= d['held_gradient_cosine'] <= 1
               for f in folds for d in f['diagnostics'].values())
    return radius, tensor, error


def main():
    actual_sha = subprocess.check_output(['git','hash-object',str(ROOT/'factorial_replay.py')],text=True).strip()
    assert actual_sha == SCRIPT_SHA
    assert {p.name for p in OUTPUT.glob('*.json')} == {f'{a}-{s}.json' for a,s in (*ANCHORS,('base',0))}
    assert (ROOT/'self-test.log').read_text().startswith('PASS:')
    checksum = hashlib.sha256((RUN/'eval-step10/panel.json').read_bytes()).hexdigest()
    base = read(OUTPUT/'base-0.json')
    assert (base['anchor'],base['checkpoint'],base['hypothetical_update']) == ('base',0,1)
    assert base['panel_sha256'] == checksum
    controls(base)
    equality = {f'{a}_vs_{b}':max(abs(r[a]-r[b])/r['tokens'] for f in base['folds'] for r in f['rows'])
                for a,b in (('sgd','momentum'),('precond_grad','adam'))}
    assert max(equality.values()) <= 2e-5
    assert all(len(f['rows']) == len(f['source_questions']) == 16 for f in base['folds'])
    panel_questions = {r['question'] for f in base['folds'] for r in f['rows']}
    assert len(panel_questions) == 32
    config_lines = [f'提交 `{SOURCE_COMMIT}` 的 `factorial_replay.py` 原样执行。冻结面板 SHA256 为 `{checksum}`。']
    lines = ['# 7168 冻结检查点的 2×2 方向回放','',
             'S = 当前裁剪梯度，M = 历史一阶矩，P = 当前梯度加坐标级二阶预条件，A = 历史一阶矩加坐标级二阶预条件。每个锚点和源折共享 Adam 逐张量更新范数及解耦衰减。',
             '', '下表为两个留出折上真实有限步 loss 改善，按 token 加权。正值表示更新后的留出 loss 更低。梯度余弦使用去衰减更新方向与留出 loss 梯度。',
             '', *config_lines, '', '## 正确性校验', '',
             f'CPU self-test 通过。Base 首步逐题、逐 token 的最大差异为 S 与 M {equality["sgd_vs_momentum"]:.2e}，P 与 A {equality["precond_grad_vs_adam"]:.2e}。','',
             '| 锚点 | 历史 Adam 最大误差 | 历史 Grafting 最大误差 | 最大逐张量范数误差 | 最大自适应方向总范数差 |',
             '| --- | ---: | ---: | ---: | ---: |']
    records={}
    for arm,step in ANCHORS:
        d=read(OUTPUT/f'{arm}-{step}.json')
        assert (d['anchor'],d['checkpoint'],d['hypothetical_update']) == (arm,step,step+1)
        assert d['panel_sha256'] == checksum
        for index,f in enumerate(d['folds']):
            assert f['source_fold']==index and len(f['rows'])==16
            assert f['source_questions']==base['folds'][index]['source_questions']
            assert [(r['question'],r['tokens']) for r in f['rows']] == [
                (r['question'],r['tokens']) for r in base['folds'][index]['rows']]
        radius,tensor,errors=controls(d)
        title=f'{LABELS[arm]} @{step}'
        records[title]=d
        lines.append(f'| {title} | {errors["adam"]:.2e} | {errors["momentum"]:.2e} | {tensor:.2e} | {radius:.2e} |')
    lines.extend(['','历史误差对比原回放两臂逐题每 token 改善。范数校验针对衰减前的方向，实际 FP32 参数移动另列。',''])
    combined_differences={}
    for no,(title,record) in enumerate(records.items()):
        summary=record['combined']
        scores=summary['gains']
        folds=summary['fold_gains']
        lines.extend([f'## {title}', '',
                      '| 方向 | 总体 loss 改善 | 源折 0 → 1 | 源折 1 → 0 | 位移 0 → 1 | 位移 1 → 0 | 梯度余弦 0 → 1 | 梯度余弦 1 → 0 |',
                      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
        for method in METHODS:
            d0,d1=(f['diagnostics'][method] for f in record['folds'])
            values=(scores[method],folds[0][method],folds[1][method])
            assert all(math.isfinite(v) for v in values)
            lines.append(f'| {method} | {values[0]:+.6f} | {values[1]:+.6f} | {values[2]:+.6f} | '
                         f'{d0["move"]:.6f} | {d1["move"]:.6f} | {d0["held_gradient_cosine"]:+.4f} | '
                         f'{d1["held_gradient_cosine"]:+.4f} |')
        lines.extend(['','| 配对差值 | loss 改善差 | 95% CI |','| --- | ---: | ---: |'])
        for name,label in CONTRASTS.items():
            contrast=summary['contrasts'][name]
            lo,hi=contrast['ci95']
            effect=contrast['delta']
            assert math.isfinite(lo) and math.isfinite(hi) and math.isfinite(effect) and lo <= hi
            if lo > 0 or hi < 0:
                combined_differences.setdefault(name,[]).append((title,'正' if lo>0 else '负'))
            lines.append(f'| {label} | {effect:+.6f} | [{lo:+.6f}, {hi:+.6f}] |')
        lines.append('')
    lines.extend(['## 结果判读',''])
    for key, label in CONTRASTS.items():
        hits = combined_differences.get(key,[])
        if hits:
            where='、'.join(f'{title} 为{sign}' for title,sign in hits)
            lines.append(f'- {label} 的区间在 {where}，其余锚点区间跨零。' if len(hits)<4
                         else f'- {label} 的区间在 {where}。')
        else:
            lines.append(f'- {label} 的四个区间均跨零。')
    lines.extend(['','每个区间用 10,000 次按留出折分层的逐题配对重采样，条件于冻结检查点、固定梯度和这 32 道题。四个正式检查点均为局部一步回放，结果描述局部方向收益。',
                  '', '[原始逐题结果](factorial-results/) · [self-test](self-test.log) · [事前协议](../FACTORIAL_PROTOCOL.md)', ''])
    write(ROOT/'FACTORIAL_REPORT.md','\n'.join(lines))


if __name__ == '__main__':
    main()
