"""Search formula fragments and rare numeric combinations independently of prose."""
from collections import Counter, defaultdict
import json
import math
import re

from scan import TRAIN, ROOT, lex, normalize, pq, problem, terms

FOLDER = ROOT / "data-audit"
DATA = json.loads((FOLDER / "matches.json").read_text())
ROWS = pq.read_table(TRAIN).to_pylist()
consumed = {entry["row"]: entry["step"] for entry in DATA["training_manifest"]}
math_span = re.compile(r"\$\$([^$]+)\$\$|\$([^$]+)\$|\\\(([\s\S]*?)\\\)|\\\[([\s\S]*?)\\\]")
number = re.compile(r"\d+(?:\.\d+)?")

def formula_keys(text):
    formulas = [lex(next(part for part in match.groups() if part is not None)) for match in math_span.finditer(text)]
    return {
        shingle for tokens in formulas for shingle in terms(tokens, 5)
        if any(t.isdigit() for t in shingle) and any(t in "+-/*^=<>" for t in shingle)
    }

def features(text):
    values = set(number.findall(normalize(text)))
    return values, formula_keys(text)

def build():
    tables = [defaultdict(set), defaultdict(set)]
    for index, row in enumerate(ROWS):
        for table, vals in zip(tables, features(problem(row))):
            for val in vals:
                table[val].add(index)
    return tables

def closest(table, values):
    scores = Counter()
    weights = {}
    for val in values:
        occurring = table.get(val, set())
        weight = math.log((len(ROWS) + 1) / (len(occurring) + 1))
        weights[val] = weight
        for row in occurring:
            scores[row] += weight
    denominator = sum(weights.values())
    return [(i, round(v / denominator, 5)) for i,v in sorted(scores.items(), key=lambda x:(-x[1], x[0]))]

def describe(row, score):
    entry = ROWS[row]
    return dict(row=row, score=score, step=consumed.get(row), answer=entry["reward_model"]["ground_truth"],
                uuid=entry["extra_info"]["index"])

def main():
    tables = build()
    results = []
    for q in DATA["findings"]:
        numeric, formulas = features(q["text"])
        item = {k:q[k] for k in ("year", "question", "exact_rows")}
        item["numbers"] = sorted(numeric)
        for mode, vals, table in zip(("numeric", "formula"), (numeric, formulas), tables):
            scores = closest(table, vals)
            item[mode] = [describe(i, s) for i, s in scores[:5]]
            item[mode+"_consumed"] = [describe(i, s) for i, s in scores if i in consumed][:5]
        results.append(item)
    (FOLDER / "structures.json").write_text(json.dumps(results, ensure_ascii=False,indent=2)+"\n")

if __name__ == "__main__":
    main()
