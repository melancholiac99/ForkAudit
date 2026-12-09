from analyze import HERE,read


def fmt(values):
    return ' | '.join(f'{v:+.5f}' for v in values)


def main():
    result=read(HERE/'summary.json')
    lines=['# 固定首步 A 的结果','',
           'original 与 residual 分别使用起点教师误差、首步后的真实剩余误差。斜杠后的数为校正权重；pooled 后的数为普通 A 的步长倍率。AA 为两次普通半步，workA 为同反传预算的三次 A。指标均为逐题平均改善，正值为优。','']
    for stage,r in result.items():
        lines.extend([f'## {stage}','','### 16 道校准题','','| 方法 | 偏好 MSE 下降 | A 改善 | F 改善 |','|---|---:|---:|---:|'])
        for name,v in r['calibration_means'].items():
            lines.append(f'| {name} | {fmt(v)} |')
        lines+=['','### 48 道新测试题','','| 方法 | 偏好 MSE 下降 | A 改善 | F 改善 | 累计位移 | 净位移 |','|---|---:|---:|---:|---:|---:|']
        raw=read(HERE/(stage+'_test.json'))['test']
        for name,v in r['means'].items():
            lines.append(f"| {name} | {fmt(v)} | {raw[name]['path']:.6f} | {raw[name]['net']:.6f} |")
        for label,s in r['outcomes'].items():
            lines+=['',f"**{label}**　校准选择　原始 {s['choice']['original']}，剩余 {s['choice']['residual']}。"]
            if s['retention']:
                a,f=s['retention']
                lines.append(f'剩余臂在测试题上保留参照 A/F 改善的 {a:.1%} 和 {f:.1%}。')
            if s['paired']:
                lines+=['','| 对照 | 选中剩余臂的偏好改善减对照 | 配对 95% 区间 |','|---|---:|---:|']
                for control,(d,lo,hi) in s['paired'].items():
                    lines.append(f'| {control} | {d:+.5f} | [{lo:+.5f}, {hi:+.5f}] |')
        lines+=['']
    (HERE/'TABLES.md').write_text('\n'.join(lines).rstrip()+'\n')


if __name__=='__main__':
    main()
