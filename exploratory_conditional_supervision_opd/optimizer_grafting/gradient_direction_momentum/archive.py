"""Generate verified training and paired AIME artifacts for GitHub."""

import csv
import gzip
import hashlib
import json
import math
import shutil

import numpy as np

from fixed_probe import PANEL
from train import HERE, ROOT

YEARS = ("aime24", "aime25")
STEPS = (10, 25, 50)
OLD = HERE.parent / "momentum_budget/formal50"
FIELDS = {
    "online_loss": "opd/loss_token_mean",
    "fixed_prefix_loss": "opd/fixed_prefix_loss",
    "preclip_gradient_norm": "actor/grad_norm",
    "clipped_gradient_norm": "optimizer/clipped_gradient_norm",
    "prior_momentum_norm": "optimizer/prior_momentum_norm",
    "momentum_norm": "optimizer/momentum_norm",
    "target_update_l2": "optimizer/target_update_l2",
    "adaptive_update_l2": "optimizer/adaptive_update_l2",
    "actual_parameter_move_l2": "selfrl/parameter_move_l2",
    "peak_allocated_gib": "perf/max_memory_allocated_gb",
    "response_tokens": "selfrl/response_tokens",
    "step_seconds": "timing_s/step",
    "fixed_prefix_seconds": "timing_s/fixed_prefix",
}


def save(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archived_interruptions():
    receipts = sorted(ROOT.glob("interrupted-*/receipt.json"))
    if not receipts:
        return []
    replays = sorted(ROOT.glob("driver.before-resume-*.jsonl"))
    records = []
    for i, receipt in enumerate(receipts):
        record = json.loads(receipt.read_text())
        if i < len(replays):
            raw = replays[i].read_bytes()
            rows = [json.loads(line) for line in raw.splitlines()]
            assert [row["step"] for row in rows] == list(range(1, record["last_logged_step"] + 1))
            discarded = rows[record["durable_step"]:]
            record["discarded_logged_gpu_hours"] = sum(2 * row["data"]["timing_s/step"] / 3600 for row in discarded)
            name = f"interrupted-attempt-{i + 1}.jsonl.gz"
            with gzip.open(HERE / name, "wb", compresslevel=6) as stream:
                stream.write(raw)
            record["archived_log"] = name
        records.append(record)
    return records


def training(last_step=50):
    assert last_step in (25, 50)
    logs = [json.loads(line) for line in (ROOT / "driver.jsonl").read_text().splitlines()]
    assert [row["step"] for row in logs] == list(range(1, last_step + 1))
    base = logs[0]["data"]["opd/fixed_prefix_base"]
    hours, tokens = 0.0, 0
    rows = []
    gain = json.loads((ROOT / "config.json").read_text())["alpha"]
    for row in logs:
        data = row["data"]
        step = row["step"]
        metrics = {k: data[v] for k, v in FIELDS.items()}
        assert all(math.isfinite(x) for x in metrics.values())
        assert int(data["optimizer/state_step"]) == step
        assert data["optimizer/first_step_native_error"] == 0
        assert math.isclose(metrics["adaptive_update_l2"], metrics["target_update_l2"], abs_tol=1e-10)
        if metrics["clipped_gradient_norm"] > 0:
            radius = gain * metrics["momentum_norm"] / (1 - 0.9**step)
            assert math.isclose(radius, metrics["adaptive_update_l2"], rel_tol=1e-9)
        if rows:
            assert math.isclose(rows[-1]["momentum_norm"], metrics["prior_momentum_norm"], rel_tol=1e-9)
        hours += 2 * metrics["step_seconds"] / 3600
        tokens += int(metrics["response_tokens"])
        rows.append(dict(step=step, **metrics, fixed_prefix_gain=base-metrics["fixed_prefix_loss"],
                         cumulative_gpu_hours=hours, cumulative_response_tokens=tokens))
    with (HERE / "training_metrics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with gzip.open(HERE / "driver.jsonl.gz", "wb", compresslevel=6) as stream:
        stream.write((ROOT / "driver.jsonl").read_bytes())
    shutil.copyfile(ROOT / "config.json", HERE / "config.json")
    resumed_launches = [json.loads(p.read_text()) for p in sorted(ROOT.glob("launch-from-*.json"))]
    for name in ("transport_benchmark.json", "transport-verified.json"):
        artifact = ROOT / name
        if artifact.is_file():
            shutil.copyfile(artifact, HERE / name)
    save("training_verification.json", dict(base_fixed_prefix_loss=base, panel_sha256=sha(PANEL),
         frozen_probe_sha256=sha(ROOT/"fixed.pt"), checkpoint_receipts={
             s: json.loads((ROOT/f"evaluated-{s}.json").read_text()) for s in STEPS if s <= last_step},
         resumed_launches=resumed_launches, interruptions=archived_interruptions()))
    return rows


def paired(new, old):
    delta = (np.array(new) - np.array(old)) * 100.0 / 12
    draws = np.random.default_rng(20261211).integers(30, size=(2, 10_000, 30))
    replicates = np.mean([delta[y, draws[y]].mean(axis=1) for y in range(2)], axis=0)
    return [delta.mean().item(), *np.percentile(replicates, [2.5, 97.5]).tolist()]


def evaluation(steps=STEPS, output_prefix=""):
    with (OLD / "aime_per_question.csv").open() as f:
        controls = {(int(r["step"]), r["year"], int(r["question_index"])): r for r in csv.DictReader(f)}
    ref = json.loads((HERE.parent / "training/intermediate_aime/per_question.json").read_text())
    old_receipts = json.loads((OLD / "aime_receipts.json").read_text())
    counts, receipts, stats = [], {}, []
    for step in steps:
        result, momentum, graft, lengths = [], [], [], []
        weights = None
        for year in YEARS:
            seen, hits, lens = set(), [0]*30, [[] for _ in range(30)]
            for lane in range(4):
                key = f"{step}/{year}/{lane}"
                shard = ROOT / "evaluation" / str(step) / year / f"{lane}.jsonl.gz"
                receipt = json.loads(shard.with_suffix(".receipt.json").read_text())
                assert receipt["sha256"] == sha(shard) and receipt["grader_sha256"] == old_receipts[key]["grader_sha256"]
                assert receipt["model"] == str(ROOT / "export" / str(step))
                if weights is None:
                    weights = receipt["weight_files"]
                assert weights == receipt["weight_files"]
                receipts[key] = receipt
                with gzip.open(shard, "rt") as stream:
                    rows = [json.loads(line) for line in stream]
                assert len(rows) == receipt["rows"] == 12 * len(range(lane, 30, 4))
                for r in rows:
                    q, j = r["question"], r["sample"]
                    assert q in range(lane, 30, 4) and 0 <= j < 12 and (q, j) not in seen
                    assert r["seed"] == 1001 + q
                    assert hashlib.sha256(json.dumps(r["prompt_ids"]).encode()).hexdigest() == ref["prompt_sha256"][year][q]
                    assert type(r["correct"]) is bool and r["correct"] == r["budget_accuracy"]["38912"]
                    assert r["length"] == len(r["ids"]) <= 38912
                    seen.add((q, j))
                    hits[q] += int(r["correct"])
                    lens[q].append(r["length"])
            assert len(seen) == 360
            m = [int(controls[step, year, q]["momentum_correct"]) for q in range(30)]
            g = [int(controls[step, year, q]["graft_same_step_correct"]) for q in range(30)]
            mean_lengths = [sum(n)/len(n) for n in lens]
            counts.extend(dict(step=step, year=year, question=q, samples=12, lightweight=hits[q],
                               momentum=m[q], graft=g[q], mean_response_length=mean_lengths[q]) for q in range(30))
            lengths.append(sum(mean_lengths)/30)
            result.append(hits)
            momentum.append(m)
            graft.append(g)
        totals = [np.sum(data, axis=1).tolist() for data in (result, momentum, graft)]
        stats.append(dict(step=step, by_year_correct=totals,
                          macro_percent=(np.mean(totals, axis=1) / 360 * 100).tolist(),
                          vs_momentum_pp=paired(result, momentum), vs_graft_pp=paired(result, graft),
                          mean_response_tokens=lengths))
    with (HERE / f"{output_prefix}aime_per_question.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(counts[0]))
        writer.writeheader()
        writer.writerows(counts)
    save(f"{output_prefix}aime_receipts.json", receipts)
    save(f"{output_prefix}aime_summary.json", dict(primary_step=25, years=YEARS, arms=["lightweight", "momentum", "graft"], steps=stats))
    return stats


def report(dynamics, stats):
    step25 = stats[1]["vs_momentum_pp"]
    verdict = "支持提升" if step25[1] > 0 else "支持下降" if step25[2] < 0 else "证据不足"
    lines = [
        "# R1 轻量版优化器 50 步实验", "",
        f"主指标为第 25 步相对 Momentum SGD 的 AIME 宏平均差，结果为 {step25[0]:+.2f} pp，按题配对 95% 区间为 [{step25[1]:+.2f}, {step25[2]:+.2f}]。按事前规则判为**{verdict}**。", "",
        "| 步 | 轻量版 AIME24 | 轻量版 AIME25 | 轻量版宏平均 | Momentum | Grafting | 相对 Momentum 配对差及 95% 区间（pp） | 平均评测回答 token（24 / 25） |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in stats:
        a, b = row["by_year_correct"][0]
        new, old, graft = row["macro_percent"]
        d, lo, hi = row["vs_momentum_pp"]
        l24, l25 = row["mean_response_tokens"]
        lines.append(f"| {row['step']} | {a}/360 | {b}/360 | {new:.2f}% | {old:.2f}% | {graft:.2f}% | {d:+.2f} [{lo:+.2f}, {hi:+.2f}] | {l24:,.0f} / {l25:,.0f} |")
    end = dynamics[-1]
    peak = max(r["peak_allocated_gib"] for r in dynamics)
    verification = json.loads((HERE / "training_verification.json").read_text())
    lines += [
        "", f"两张 A100 共计 {end['cumulative_gpu_hours']:.2f} 训练 GPU 小时，生成 {end['cumulative_response_tokens']:,} 个训练回答 token，训练记录的峰值 PyTorch 显存为 {peak:.2f} GiB。训练计时含固定前缀监测，评测单独运行。",
        "", "逐步表记录裁剪前后梯度、旧与新动量、衰减前目标和实际更新长度、最终参数移动、固定前缀与在线 loss。第 1 步使用同一梯度复现原 Momentum 原生更新。历史对照使用四卡，这次使用两卡。区间以单条训练轨迹为条件。",
    ]
    for launch in verification["resumed_launches"]:
        restoration = "已恢复" if launch["rollout_rng_restored"] else "未恢复"
        lines.extend(["", f"从第 {launch['start_step']} 步完整模型和优化器状态续训，通信路径为 {launch['transport']}，rollout 随机状态{restoration}。"])
    for event in verification["interruptions"]:
        if "discarded_logged_gpu_hours" in event:
            lines.extend(["", f"第 {event['incomplete_step']} 步首次保存时触发主机内存保护。已从第 {event['durable_step']} 步恢复。作废轨迹中已落盘的重复步骤额外用时 {event['discarded_logged_gpu_hours']:.2f} GPU 小时，部分写入、中间启动耗时另计。 [中断日志]({event['archived_log']})"])
    transport_check = HERE / "transport-verified.json"
    if transport_check.is_file():
        speed = json.loads(transport_check.read_text())
        lines.extend(["", f"切换前第 8–10 步的中位耗时为 {speed['timing_before_median_seconds']:.1f} 秒，切换后第 11–12 步为 {speed['timing_after_median_seconds']:.1f} 秒。两段使用同一轨迹上的不同训练批次。 [通信与续训核验](transport-verified.json)"])
    lines.extend(["", "[训练逐步表](training_metrics.csv) · [逐题成绩](aime_per_question.csv) · [配对汇总](aime_summary.json) · [评测回执](aime_receipts.json) · [协议](PROTOCOL.md)"])
    (HERE / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report(training(), evaluation())
