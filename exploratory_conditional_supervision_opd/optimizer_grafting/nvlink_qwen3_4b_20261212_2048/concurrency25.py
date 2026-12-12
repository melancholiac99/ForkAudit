"""Verify each final record against the per-question journal that produced it."""
from pathlib import Path
import ast
import gzip
import json
import re

root = Path(__file__).resolve().parent
folder = root / "eval-step25"
origins = {
    "adam": {59170: 40, 59878: 40, 61500: 64, 61499: 64},
    "momentum": {61341: 64, 61334: 64},
}
result = {}
for arm, limits in origins.items():
    configured = []
    for lane in (0, 1):
        logs = (root / f"{arm}-25-{lane}.log").read_text()
        configured.extend(ast.literal_eval(line)["max_num_seqs"] for line in re.findall(r"non-default args: (\{.*\})", logs))
    assert sorted(configured) == sorted(limits.values())
    answer_rows = {}
    for shard in sorted(folder.glob(f"{arm}-[01]-???.jsonl.gz")):
        with gzip.open(shard, "rt") as stream:
            for row in map(json.loads, stream):
                key = row["year"], row["question"], row["sample"]
                assert key not in answer_rows
                answer_rows[key] = row
    assert len(answer_rows) == 720
    questions = {}
    for journal in sorted(folder.glob(f"{arm}-*.partial")):
        match = re.search(r"\.(\d+)\.(202[45])-(\d+)\.partial$", journal.name)
        if match is None:
            continue
        pid, year, question = map(int, match.groups())
        with gzip.open(journal, "rt") as stream:
            rows = list(map(json.loads, stream))
        if len(rows) == 12 and {r["sample"] for r in rows} == set(range(12)) and all(
            r == answer_rows[year, question, r["sample"]] for r in rows
        ):
            assert (year, question) not in questions
            questions[year, question] = {"year": year, "question": question, "requests": 12,
                                           "process": pid, "max_num_seqs": limits[pid]}
    assert len(questions) == 60
    assert sum(x["max_num_seqs"] == 40 for x in questions.values()) == (14 if arm == "adam" else 0)
    result[arm] = [questions[key] for key in sorted(questions)]
(root / "concurrency25.json").write_text(json.dumps(result, indent=2) + "\n")
