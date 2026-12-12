"""Read-only fixed-prefix loss, with Base Top-16 and frozen teacher advantages."""

import os
from functools import lru_cache
from pathlib import Path

import torch

PANEL = Path("/mnt/data3/ForkAudit/fork-branched-opd/conditional-feedback/diagnostic.pt")
MODELS = PANEL.parents[1] / "selfrl-opd"


@torch.inference_mode()
def prepare(path):
    from transformers import AutoModelForCausalLM

    bank = torch.load(PANEL, weights_only=False, map_location="cpu")
    assert len(bank) == 32
    models = [
        AutoModelForCausalLM.from_pretrained(MODELS / name, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
        for name in ("student", "teacher")
    ]
    prompt_width = max(len(row["prompt"]) for row in bank)
    response_width = max(len(row["answer"]) for row in bank)
    width = prompt_width + response_width
    batch = {
        "input_ids": torch.full((32, width), models[0].config.pad_token_id or 0, dtype=torch.long),
        "attention_mask": torch.zeros((32, width), dtype=torch.long),
        "responses": torch.zeros((32, response_width), dtype=torch.long),
        "target_ids": torch.zeros((32, response_width, 16), dtype=torch.long),
    }
    p0 = torch.zeros((32, response_width, 16), dtype=torch.float32)
    adv = torch.zeros_like(p0)
    mask = torch.zeros((32, response_width), dtype=torch.bool)
    for i, row in enumerate(bank):
        prompt, answer = torch.as_tensor(row["prompt"]), torch.as_tensor(row["answer"])
        tokens = torch.cat([prompt, answer]).cuda()[None]
        start, size = prompt_width - len(prompt), len(answer)
        batch["input_ids"][i, start:prompt_width + size] = tokens.cpu()
        batch["attention_mask"][i, start:prompt_width + size] = 1
        batch["responses"][i, :size] = answer
        mask[i, :size] = True
        hidden = [
            model.model(tokens, use_cache=False).last_hidden_state[0, len(prompt)-1:-1]
            for model in models
        ]
        for off in range(0, size, 64):
            sl = slice(off, min(off + 64, size))
            p, ids = models[0].lm_head(hidden[0][sl]).float().log_softmax(-1).topk(16)
            q = models[1].lm_head(hidden[1][sl]).float().log_softmax(-1).gather(1, ids)
            batch["target_ids"][i, sl] = ids.cpu()
            p0[i, sl] = p.cpu()
            adv[i, sl] = (p.softmax(-1) * (q - p)).cpu()
    batch["position_ids"] = (batch["attention_mask"].cumsum(-1) - 1).clamp_min(0)
    temp = path.with_suffix(".tmp")
    torch.save(dict(batch=batch, p0=p0, adv=adv, mask=mask, qids=[str(r["qid"]) for r in bank]), temp)
    temp.replace(path)


@lru_cache(maxsize=1)
def load():
    return torch.load(os.environ["OPD_FIXED_PROBE"], weights_only=True, map_location="cpu")


def measure(worker_group):
    from verl import DataProto

    probe = load()
    data = DataProto.from_dict(tensors=probe["batch"])
    logits = worker_group.compute_log_probs_for_ids(data).batch["student_log_probs_on_teacher_ids"].cpu()
    mask = probe["mask"]
    advantage = probe["adv"][mask].double()
    ratio = (logits[mask].double() - probe["p0"][mask].double()).clamp(-20, 20).exp()
    objective = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
    objective = torch.where(advantage < 0, torch.maximum(objective, 3 * advantage), objective)
    return -objective.sum().item() / mask.sum().item()


if __name__ == "__main__":
    import sys

    prepare(Path(sys.argv[1]))
