"""Summarize both held-out folds and compare with the native gradient replay."""
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = ('A', 'F', 'R', 'M', 'GC', 'EC')
OLD = json.loads((HERE.parent / 'cross_prompt_gradient/results.json').read_text())


def read_fold(fit):
    data = json.loads((HERE / f'fold{fit}.json').read_text())
    test = data['test']
    assert test == 1 - fit
    native = OLD['folds'][test]
    check = {a: math.sqrt(data['test_norm2'][a]) / native['norms'][a] - 1 for a in 'AFRM'}
    check['F/R dot'] = data['test_FR_dot'] / native['dot'] - 1
    gains = {a: math.sqrt(data['test_norm2'][a] / data['label_norm2'][a]) for a in ARMS}
    spaces = {}
    for name, space in {'A轴': data['baseline'], **data['subspaces']}.items():
        captured = {a: math.sqrt(space['energy_fraction'][a]) for a in ARMS}
        assert all(0 <= value <= 1.001 for value in captured.values())
        spaces[name] = dict(**space, norm_capture=captured,
                            projected_gain={a: gains[a] * captured[a] for a in ARMS},
                            mean_absolute_relative_gain_error=mean(abs(x - 1) for x in captured.values()))
    for a in ARMS:
        fractions = [spaces[k]['energy_fraction'][a] for k in ('1', '4', '8')]
        assert fractions == sorted(fractions)
    return dict(test=test, fit=fit, native_reference_relative_difference=check, true_gain=gains,
                actual_gradient_norm={a: math.sqrt(data['test_norm2'][a]) for a in ARMS}, spaces=spaces,
                steps=len(data['ritz_history']), elapsed_seconds=data['elapsed'],
                max_verified_residual=max(data['verified_eigen_residual']),
                max_adjoint_error=max(row['adjoint_relative'] for row in data['ritz_history']))


def ca_panel(directory):
    lines = ['## 核心对象 C−A 的补测', '',
             '原始六组结果漏测了教师监督重构误差 C−A。此处对留出题单独计算 G_C−G_A，覆盖率为其投影平方范数除以其自身平方范数。κ 与该覆盖率使用不同分母。',
             '', '|测试折|空间|C−A 投影能量|C−A 总能量|C−A 覆盖率|A 覆盖率|',
             '|---|---|---:|---:|---:|---:|']
    pending = []
    checks = []
    comparisons = []
    for test in (0, 1):
        receipt = directory / f'ca_fold{1-test}.json'
        if not receipt.exists():
            pending.append(str(test))
            continue
        data = json.loads(receipt.read_text())
        assert data['test'] == test and data['fit'] == 1 - test
        denominator = data['test_norm2']['CA']
        assert denominator > 0
        for name, stats in {'A轴': data['baseline'], **data['subspaces']}.items():
            energy = stats['projected_energy']['CA']
            ca = stats['energy_fraction']['CA']
            assert math.isclose(energy / denominator, ca) and 0 <= ca <= 1.001
            lines.append(f"|{test}|{name}|{energy:.6g}|{denominator:.6g}|{ca:.2%}|{stats['energy_fraction']['A']:.2%}|")
        if data['A_coverage_difference']:
            max_a = max(map(abs, data['A_coverage_difference'].values())) * 100
            max_ritz = max(map(abs, data['ritz_relative_difference']))
            max_residual = max(data['verified_eigen_residual'])
            comparisons.append((data['subspaces']['8']['energy_fraction'], data['baseline']['energy_fraction']))
            norm_ratio = math.sqrt(denominator / data['test_norm2']['A'])
            top = data['subspaces']['8']['projected_energy']
            top_ratio = math.sqrt(top['CA'] / top['A'])
            checks.append(f'|{test}|{norm_ratio:.2%}|{top_ratio:.2%}|{max_a:.5f}|{max_ritz:.5%}|{max_residual:.2%}|')
    if checks:
        lines += ['', '误差范数相对完整 A 的大小，以及与原谱回执的数值复核。A 覆盖率复现偏差为 k=1、4、8 中最大的绝对百分点差。', '',
                  '|测试折|总误差范数 / A 范数|前八维误差范数 / 前八维 A 范数|A 覆盖率复现偏差（pp）|前八特征值最大相对复现偏差|最大特征残差|',
                  '|---|---:|---:|---:|---:|---:|', *checks]
    if pending:
        lines += ['', '测试折 ' + '、'.join(pending) + ' 尚无补测回执，C−A 的高增益模态覆盖率仍待直接测量。']
    elif len(comparisons) == 2:
        ca_range = ' 和 '.join(f"{top['CA']:.2%}" for top, axis in comparisons)
        a_range = ' 和 '.join(f"{top['A']:.2%}" for top, axis in comparisons)
        ca_axis = ' 和 '.join(f"{axis['CA']:.3%}" for top, axis in comparisons)
        lines += ['', f'两折前八维对 C−A 的覆盖率为 {ca_range}，对 A 为 {a_range}。在另一半题的 A 单轴上，C−A 覆盖率为 {ca_axis}。该投影测量的是已经聚合的梯度，无法区分正交补内各模态的增益，也不能单独解释 50 步后的任务准确率。']
    return lines


def render(folds):
    lines = ['# 学生 Jacobian 的高增益方向能解释哪些监督的参数梯度？', '',
             '冻结历史 Base 的 64 条轨迹、129,979 个回答位置。每次用 32 题拟合，再换到另外 32 题评估。拟合只使用学生在每个位置的 Top-16 候选及其全词表对数概率对全部参数的 Jacobian。每个有效位置与排名在拟合中等权。对比基线是拟合题上完整教师监督 A 的一个单位参数梯度方向。', '',
             '## 未见题上的参数梯度投影', '',
             'A、F、R、μ-only、G−C、E−C 六列为子空间内梯度平方范数占比。末列为 F 与 R 的投影内积除以完整内积。若轴外内积为负，此比例可以超过 100%。', '',
             '|测试折|拟合题上的方向|A|F|R|μ-only|G−C|E−C|F/R 内积占比|',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for fold in folds:
        for name, space in fold['spaces'].items():
            label = '完整监督 A 单轴' if name == 'A轴' else f'学生前 {name} 维'
            cells = [str(fold['test']), label, *(f"{space['energy_fraction'][a]:.2%}" for a in ARMS),
                     f"{space['signed_FR_share']:.2%}"]
            lines.append('|' + '|'.join(cells) + '|')
    lines += ['', '## 绝对参数增益', '',
              '增益为真实聚合参数梯度范数除以含历史 actor 归约权重的 advantage 向量范数。投影估计在同一测试监督上使用 JVP 计算子空间内的参数梯度范数。这个量依赖实际监督，不能凭学生输入单独算出。', '',
              '|测试折|空间|A|F|R|μ-only|G−C|E−C|',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for fold in folds:
        gains = {'完整': fold['true_gain'], **{k: v['projected_gain'] for k, v in fold['spaces'].items()}}
        for name, values in gains.items():
            lines.append('|' + '|'.join([str(fold['test']), name, *(f'{values[a]:.1f}' for a in ARMS)]) + '|')
    lines += ['', '## 解释与数值复核', '',
              '在本次跨题对照中，学生的前八个高增益方向更容易承接 E−C，对 G−C 的覆盖弱。解释 F 与 R 的正内积时，另一半题的单个 A 方向优于这八维。学生通用敏感性能够区分两类扰动的传递，对真实教师监督形成的跨题共同作用只给出部分解释。', '',
              '同一冻结状态上的 advantage 满足 F + R = A + μ-only，因此如果 μ-only 梯度小，本批 A 天然接近 F 与 R 的向量和。更有辨别力的是把 A 方向取自另一半题，以及直接与同一训练题上拟合的教师盲谱比较。', '',
              'μ-only 说明投影的比例与作用大小须分开看。它的梯度在学生高增益空间内占比较大，但其原始参数梯度很小。历史训练的 AIME Macro 上，μ-only 相对 Base 为 −1.11 pp，题级配对区间 [−4.03, +1.81]。此冻结实验无法判定哪些梯度成分造成了最终的任务收益。', '',
              '|拟合折|Lanczos 步数|前八方向最大实测相对特征残差|最大伴随能量误差|耗时（秒）|',
              '|---|---:|---:|---:|---:|']
    for fold in folds:
        lines.append(f"|{fold['fit']}|{fold['steps']}|{fold['max_verified_residual']:.3%}|"
                     f"{fold['max_adjoint_error']:.3%}|{fold['elapsed_seconds']:.0f}|")
    lines += ['', '使用四张 A800 40 GB，FP32 前后向并允许 TF32 矩阵乘，内积和范数用 FP64 累积。下表是相对历史原生反传的有符号偏差。μ-only 的原始梯度小，对精度更敏感。', '',
              '|测试折|A 范数|F 范数|R 范数|μ-only 范数|F·R|', '|---|---:|---:|---:|---:|---:|']
    for fold in folds:
        errors = fold['native_reference_relative_difference']
        lines.append('|' + '|'.join([str(fold['test']), *(f'{errors[k]:+.2%}' for k in (*'AFRM', 'F/R dot'))]) + '|')
    lines += ['', '两折是同一批次的互换检验。谱结论限于 Base、上述坐标度量和前八维。此前 κ 的分母还包含单位置映射能量，属于另一个谱问题。当前证据也未比较不同教师在同一学生上的方向，不能把 A 轴的优势全部归因于教师身份。', '',
              '## 复现', '',
              '在历史 ForkAudit GPU 环境中，先用 capture.py 导出冻结批次的原生归约系数与六组 advantage，再运行 bash run.sh 和 python report.py。spectrum.py 检查每条提示的哈希、所属折和有效位置数。fold0.json 与 fold1.json 按拟合折命名，保存 Ritz 值、残差、各监督的投影系数和范数。comparison.json 按测试折排序。补测入口是 bash run.sh --ca；ca_fold0.json 和 ca_fold1.json 保存 C−A 的投影分子、分母和 A 参照复核。']
    lines[4:4] = ca_panel(HERE) + ['']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    folds = sorted((read_fold(fit) for fit in (0, 1)), key=lambda item: item['test'])
    for fold in folds:
        path = HERE / f"ca_fold{fold['fit']}.json"
        if path.exists():
            data = json.loads(path.read_text())
            assert data['test'] == fold['test']
            fold['ca_replay'] = {key: data[key] for key in (
                'test_norm2', 'baseline', 'subspaces', 'A_coverage_difference',
                'ritz_relative_difference', 'verified_eigen_residual', 'elapsed')}
            fold['ca_replay']['receipt'] = path.name
    (HERE / 'comparison.json').write_text(json.dumps(folds, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    (HERE / 'REPORT.md').write_text(render(folds))
