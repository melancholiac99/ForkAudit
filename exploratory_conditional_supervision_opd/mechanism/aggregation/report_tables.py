from pathlib import Path
import json

root = Path(__file__).resolve().parent
data = json.loads((root/'results.json').read_text())
lines = []
for stage, d in data.items():
    lines += [f"## {'初始学生' if stage=='base' else 'A@25'}",'',
              f"{d['batch']['trajectories']} 条回答，共 {d['batch']['states']:,} 个有效位置。每个信号使用八套 token 符号与 {len(d['signals']['A']['trajectory_draws'])} 套轨迹符号。",'',
              '|信号|Logit 能量|单位置能量 T|单轨迹能量 H|聚合能量 N|轨迹内 H/T ± SE|轨迹间 N/H ± SE|总 κ|',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,r in d['signals'].items():
        lines.append(f"|{name}|{r['logit']:.4g}|{r['token']:.5g}|{r['traj']:.5g}|{r['aggregate']:.5g}|{r['within']:.2f} ± {r['within_mcse']:.2f}|{r['between']:.2f} ± {r['between_mcse']:.2f}|{r['kappa']:.2f}|")
    lines += ['','|信号|轨迹内净交叉项 H−T|轨迹间净交叉项 N−H|两项之差（间减内）± SE|',
              '|---|---:|---:|---:|']
    for name,r in d['signals'].items():
        lines.append(f"|{name}|{r['intra_net']:.5g}|{r['inter_net']:.5g}|{r['inter_minus_intra']:.5g} ± {r['net_difference_mcse']:.3g}|")
    lines += ['','|干预|相对映射 M|相对轨迹内因子|相对轨迹间因子|总 K|直接测量的误差传递系数|',
              '|---|---:|---:|---:|---:|---:|']
    for name,r in d['factors'].items():
        lines.append(f"|{name}|{r['M']:.3f}|{r['within_factor']:.3f}|{r['between_factor']:.3f}|{r['K']:.3f}|{r['direct']:.3f}|")
    c = d['E_vs_G_factors']
    lines.extend(['', f"E−C 相对 G−C 的传递系数比为 {c['direct']:.2f}，分解为 {c['M']:.2f}（单位置映射）× {c['within_factor']:.2f}（轨迹内）× {c['between_factor']:.2f}（轨迹间）。",'',
                  f"新增整批反传 {d['new_batch_backwards']} 次。四卡作业耗时 {d['launch_seconds']/60:.2f} 分钟，合计 {d['allocated_gpu_hours']:.2f} 分配 GPU·小时。记录的单卡 PyTorch 峰值为 {d['peak_allocated_per_gpu_bytes']/2**30:.2f} GiB。作业目录常规文件合计 {d['run_directory_file_bytes']/2**20:.1f} MiB；未写参数梯度文件。",''])
print('\n'.join(lines))
