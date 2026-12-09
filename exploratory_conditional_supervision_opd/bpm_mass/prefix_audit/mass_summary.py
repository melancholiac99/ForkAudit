"""Summarize the prespecified secondary census and its same-token block comparison."""
from panel import HERE, WORK, design, hash_ids, save
from statistics import median


def report():
    root=WORK/'mass_census'
    pts=design.read(root/'points.json')
    caches={a:design.read(root/'cuda'/(a+'.json')) for a in ('Base','Mass','Teacher')}
    for a,c in caches.items():
        assert c['model']==a and c['backend']=='cuda' and c['panel']==design.sha(root/'points.json')
        assert set(c['rows'])==set(map(str,range(len(pts))))
    out=[]
    for j,p in enumerate(pts):
        out.append(dict(index=p['index'],id=p['id'],site=p['site'],end=p['end'],source=p['source'],
              period=p['period'],actual=p['actual'],prefix_sha256=hash_ids(p['prefix']),
              pred={a:c['rows'][str(j)] for a,c in caches.items()}))
    save(HERE/'mass_predictions.json',dict(rows=out,source_sha256=design.sha(root/'points.json'),
                                           mass_policy_sha256=caches['Mass']['weights_sha256']))
    lines=['## 全部 64 道 Base 能停而 Mass 触顶的题','',
      '下表按每个位置分别统计三个模型的原生停止事件。最后一列是同一前缀的逐例差值中位数。Base 终点是其原轨迹下一步实际结束的位置。最后的完整方框只是格式标记。','',
      '| 位置 | n | Base / Mass / 教师贪心停止数 | Base / Mass / 教师停止概率中位数 | Mass − Base（百分点） |',
      '|---|---:|---:|---:|---:|']
    for kind,name in [('base_stop','Base 实际结束前'),('base_box','Base 最后方框刚闭合'),
                      ('own_box','Mass 最后方框刚闭合'),('repeat','Mass 重复块入口')]:
        rows=[r['pred'] for r in out if r['site']==kind]
        if not rows:continue
        flags=' / '.join(str(sum(r[a]['top_is_stop'] for r in rows)) for a in caches)
        probs=' / '.join(f"{100*median(r[a]['stop'] for r in rows):.4g}%" for a in caches)
        diffs=[r['Mass']['stop']-r['Base']['stop'] for r in rows]
        lines.append(f"| {name} | {len(rows)} | {flags} | {probs} | {100*median(diffs):+.4g} |")
    ends=[r['pred'] for r in out if r['site']=='base_stop']
    flips=sum(r['Base']['top_is_stop'] and not r['Mass']['top_is_stop'] for r in ends)
    reverse=sum(not r['Base']['top_is_stop'] and r['Mass']['top_is_stop'] for r in ends)
    rps=[r['pred'] for r in out if r['site']=='repeat']
    gain=[r['Mass']['block_mean_logprob']-r['Base']['block_mean_logprob'] for r in rps]
    inc=sum(d>0 for d in gain)
    lines+=['',f"在 Base 实际结束前，由 Base 贪心选停止变成 Mass 选继续的有 {flips} 题，反方向 {reverse} 题。每题的最高概率继续 token 见逐位置文件。",
       '',f"对确定进入精确重复的 {len(rps)} 条 Mass 轨迹，固定入口前缀和接下来的整段实际 token，比较第二次拷贝的平均条件 log probability。Mass 相对 Base 在 {inc}/{len(gain)} 条上提高，中位差为 {median(gain):+.4f} nats/学生 token。教师在 {sum(r['Teacher']['byte_compatible'] for r in rps)}/{len(rps)} 个起点的原生首选与实际后续文本开头相容。这个教师统计不能替代整段评分，也没有验证整段在数学上正确。",
       '',f"对上述重复入口的原轨迹下一 token，Mass 前向重算与档案在 {sum(r['Mass']['actual_is_top'] for r in rps)}/{len(rps)} 个位置一致。"]
    own=[r['pred'] for r in out if r['site']=='own_box']
    lines+=['',f"仅 {len(own)}/{len(ends)} 条 Mass 新增截断轨迹在预算内出现完整方框。其中方框闭合后，Mass 首选停止 {sum(r['Mass']['top_is_stop'] for r in own)} 次，教师首选停止 {sum(r['Teacher']['top_is_stop'] for r in own)} 次。有合理收尾机会时确实可能错过；在多数新增截断轨迹中，连这一个可观察的答案格式标记都未出现。",
            '',f"在 Base 原生结束前，Mass 保留了 {sum(r['Mass']['top_is_stop'] for r in ends)}/{len(ends)} 个贪心停止选择。重复入口处 Base、Mass 和教师的贪心停止数依次为 {sum(r['Base']['top_is_stop'] for r in rps)}、{sum(r['Mass']['top_is_stop'] for r in rps)}、{sum(r['Teacher']['top_is_stop'] for r in rps)}。这更支持检查学生在作答中途如何进入并维持重复。重复块是从 Mass 实际生成的轨迹中选出的，因而 {inc}/{len(gain)} 不能外推到任意前缀，也不能单独证明上游截断处理差异造成了退化。"]
    return lines


def numerical_check(rows):
    out=[]
    stored=HERE/'numerics.json'
    for m in ('Base','Teacher'):
        snapshot=WORK/f'crosscheck-{m}.json'
        if snapshot.is_file():
            cpu=design.read(snapshot)
            assert cpu['panel']==design.sha(WORK/'points.json')
            matched=cpu['rows']
        else:
            matched={str(r['index']):dict(stop=r['cpu_stop'],top=r['cpu_top'])
                     for r in design.read(stored) if r['model']==m}
            full=WORK/f'{m}.json'
            if full.is_file():
                cpu=design.read(full)
                assert cpu['panel']==design.sha(WORK/'points.json')
                matched={j:cpu['rows'][j] for j in matched}
        for j,r in matched.items():
            g=rows[int(j)]['pred'][m]
            out.append(dict(index=int(j),model=m,gpu_stop=g['stop'],cpu_stop=r['stop'],
                            gpu_top=g['top'],cpu_top=r['top']))
    save(HERE/'numerics.json',out)
    return (f"另保留 CPU 已完成的 {len(out)} 个位置×模型复算值（可包含同一前缀上的相邻或重复标记）。"
      f"与 GPU 首选一致 {sum(r['gpu_top']==r['cpu_top'] for r in out)}/{len(out)}，停止概率绝对差中位数为 "
      f"{100*median(abs(r['gpu_stop']-r['cpu_stop']) for r in out):.3g} 个百分点。")
