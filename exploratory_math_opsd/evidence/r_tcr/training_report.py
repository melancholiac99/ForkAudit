"""Publish training-only diagnostics while the AIME24 decision is pending."""
from finish import monitoring
from train import HERE,OUT
from launch import read,save

if __name__=='__main__':
    trained=read(OUT/'trained.json')
    metrics=monitoring()
    save(HERE/'training_metrics.json',dict(checkpoints=trained['adapters'],**metrics))
    lines=['# R-TCR 训练指标','', '|步数|自然结束|触顶|平均生成 token|教师完整 KL|熵|clipped KL|实际投影率|非空位置余弦前 / 后|梯度比 P99 / 最大|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,v in metrics['windows'].items():
        a=v['all']; n=v['nonempty']; ratios=a['ratio_p50_p90_p99_max']
        lines.append(f"|{k-24}–{k}|{v['natural']:.2%}|{v['cap']:.2%}|{v['mean_length']:.1f}|{a['full_kl_mean']:.4f}|{a['entropy_mean']:.4f}|{a['clipped_kl_mean']:.4f}|{a['projected_mean']:.2%}|{n['cos_before']:.3f} / {n['cos_after']:.3f}|{ratios[2]:.3f} / {ratios[3]:.3f}|")
    (HERE/'TRAINING.md').write_text('\n'.join(lines)+'\n')
