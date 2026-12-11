# Qwen3 7168 训练入口

环境、入口、源代码副本、模型、数据和训练产物均放在数据盘。本机启动并挂载数据盘后，可直接运行入口脚本。日常训练无需先在 NVMe 上重装 Python 包。离线安装包保存在 `/root/data/forkaudit/setup/recovery-wheelhouse` 和 `recovery-wheel-cache`。

运行无训练的依赖与输入检查：

```bash
/root/data/forkaudit/runtime/train-qwen3.sh --check
```

使用四张 A800 从同一个 Base 开始一组 50 步训练：

```bash
/root/data/forkaudit/runtime/train-qwen3.sh /root/data/forkaudit/runs/example-adam \
  --arm adam --steps 50 --save-steps 5 10 25 50
```

`--arm graft` 选择第一代 Grafting。请使用尚不存在的输出目录。脚本默认 7168 回答 token、四卡、CUDA Graph，与本轮训练参数一致。启动时需要 GPU 驱动和数据盘挂载，运行脚本才会开始训练。
