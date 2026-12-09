"""Re-extract and score archived token prefixes using the active benchmark grader."""
import json
from run import ARMS, BASE, HERE, OUT, AutoTokenizer, answers_at_budgets, graders, questions, save

ids = set(json.loads((HERE / 'manifest.json').read_text())['ids'])
qs = questions('math500')
tok = AutoTokenizer.from_pretrained(BASE)
extract, grade = graders()
dest = OUT / 'cap16'
total = saved = changed = count = 0
for arm in ARMS:
    for file in sorted(OUT.glob(f'{arm}-*.json')):
        src = json.loads(file.read_text())
        i = src['id']
        assert i in ids and src['arm'] == arm
        path = dest / file.name
        row = json.loads(path.read_text())
        tokens = src['tokens'][:16384]
        assert row['tokens'] == tokens and row['prompt'] == src['prompt']
        answers = answers_at_budgets(tok, tokens, [4096, 16384], extract)
        correct = [bool(a and grade(a, str(qs[i]['answer']))) for a in answers]
        changed += int((row['answers'], row['correct']) != (answers, correct))
        row.update(answers=answers, correct=correct, source='archived_32k_prefix_regraded')
        save(path, row)
        total += len(src['tokens'])
        saved += len(src['tokens']) - len(tokens)
        count += 1
receipt = dict(regraded=count, changed_rows=changed, original_tokens=total, saved_tokens=saved)
save(dest / 'regrade_receipt.json', receipt)
print(receipt)
