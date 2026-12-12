from pathlib import Path
import json
import math
import statistics

import yaml

ROOT = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text())

def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def summarize(arm):
    original = ROOT / f"{arm}-formal"
    continued = ROOT / f"{arm}-continue50"
    end = read(continued / "completed.json")
    assert end["arm"] == arm and end["start"] == 25 and end["end"] == 50 and end["samples"] == 3200
    a = yaml.safe_load((original / "resolved.yaml").read_text())
    b = yaml.safe_load((continued / "resolved.yaml").read_text())
    assert all(a[key] == b[key] for key in ("algorithm", "actor_rollout_ref", "data", "reward_model"))
    before = read(original / "trajectory.json")
    update = read_lines(continued / "optimizer.jsonl")
    driver = [x for x in read_lines(continued / "driver.jsonl") if "actor/grad_norm" in x["data"]]
    assert [x["step"] for x in update] == [x["step"] for x in driver] == list(range(26,51))
    distance = before[-1]["distance"]
    samples = before[-1]["answer_tokens"]
    wall = 0.0
    continued_rows = []
    for receipt, event in zip(update, driver, strict=True):
        x = event["data"]
        assert receipt["arm"] == arm and receipt["logical_tensors"] == 398
        assert receipt["lr"] == 1e-6 and 0 < x["response_length/mean"] <= 2048
        assert x["training/rollout_probs_diff_valid"] == 1 and x["actor/grad_norm"] > 0
        distance += receipt["update_norm"]
        samples += round(64*x["response_length/mean"])
        wall += x["timing_s/step"]
        continued_rows.append(dict(step=event["step"], loss=-x["critic/advantages/mean_sum_over_k"],
              entropy=x["actor/entropy"], grad_norm=x["actor/grad_norm"],
              clipping_scale=min(1.,1./(x["actor/grad_norm"]+1e-6)), update=receipt["update_norm"],
              distance=distance, answer_tokens=samples, mean_length=x["response_length/mean"],
              cap=x["response_length/clip_ratio"], gpu_hours=before[-1]["gpu_hours"]+4*wall/3600,
              allocated_gb=x["perf/max_memory_allocated_gb"], reserved_gb=x["perf/max_memory_reserved_gb"],
              sync_prob_diff=x["training/rollout_probs_diff_mean"]))
    (continued / "trajectory.json").write_text(json.dumps(before+continued_rows,indent=2,allow_nan=False)+"\n")
    return before[-1], continued_rows[-1], statistics.mean(x["loss"] for x in continued_rows[-5:]), 4*wall/3600


if __name__ == "__main__":
    report = ["# Qwen3-4B AdamW 与 Global Momentum 续训到第 50 步", "",
              "两组从各自完整第 25 步权重、优化器、随机状态和数据加载器断点恢复。25 步时已读取 1,600 条 DAPO 样本，50 步时累计 3,200 条。"
              "延用 2,048 token 上限、全参数 Student Top-16 OPD、batch 64 与 1e−6。Momentum 固定系数由原检查点恢复。",
              "", "| 方法 | 第 25 步在线 loss | 第 50 步在线 loss | 最后 5 步均值 | 总回答 token | 累计实际位移 | 续训 GPU 小时 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in ("adam", "momentum"):
        before, end, mean, hours = summarize(arm)
        report.append(f"| {arm} | {before['loss']:.6f} | {end['loss']:.6f} | {mean:.6f} | {end['answer_tokens']:,} | {end['distance']:.6f} | {hours:.3f} |")
    report.extend(["", "续训 GPU 小时按训练步计时乘四卡计算。两份第 50 步检查点各自保存四个权重、优化器与附加状态分片，以及数据加载器状态。"
                   "在线 loss 取各自生成轨迹，无法直接替代第 50 步的固定前缀 loss 或 AIME。"])
    (ROOT / "REPORT50.md").write_text("\n".join(report)+"\n")
