import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from grade_aime import correct


def last_box(text):
    start = text.rfind(r"\boxed{")
    if start < 0:
        return ""
    start += len(r"\boxed{")
    depth = 1
    for position in range(start, len(text)):
        depth += (text[position] == "{") - (text[position] == "}")
        if not depth:
            return text[start:position].strip()
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    tags = {tag:tok.encode(tag, add_special_tokens=False) for tag in ('<think>', '</think>')}
    assert all(len(x) == 1 for x in tags.values())
    prompt_tails = {
        str(flag): tok.apply_chat_template([{'role':'user','content':'Test'}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=flag).split('<|im_start|>assistant')[-1]
        for flag in (False, True)
    }
    result = {'ids': tags, 'template_assistant_prefix': prompt_tails, 'arms': {}}
    for arm in ('adam', 'graft'):
        outcomes = Counter()
        observations = []
        for f in sorted(args.eval.glob(f'{arm}-[01]-[0-9][0-9][0-9].jsonl.gz')):
            with gzip.open(f, 'rt') as handle:
                for line in handle:
                    row = json.loads(line)
                    ids = row['ids']
                    opens = ids.count(tags['<think>'][0])
                    closes = [i for i, item in enumerate(ids) if item == tags['</think>'][0]]
                    is_correct = correct(row['answer'], row['gold'])
                    outcomes['total'] += 1
                    outcomes['correct'] += is_correct
                    outcomes['with_open'] += opens > 0
                    outcomes['with_close'] += bool(closes)
                    if not closes:
                        continue
                    split = closes[0]
                    before, after = (tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                                     for tokens in (ids[:split], ids[split+1:]))
                    observations.append(dict(key=[row['year'],row['question'],row['sample']],
                                             correct=is_correct, capped=row['stop'] == 'length',
                                             close_position=split+1, close_count=len(closes),
                                             suffix_tokens=len(ids)-split-1, length=len(ids),
                                             box_before=bool(last_box(before)), box_after=bool(last_box(after)),
                                             before_correct=correct(last_box(before), row["gold"]),
                                             after_correct=correct(last_box(after), row["gold"])))
        assert outcomes['total'] == 720
        summary = dict(outcomes)
        for name in ('with_open','with_close','correct'):
            summary[name] = outcomes[name]
        if observations:
            summary.update(close_correct=sum(x['correct'] for x in observations),
                           close_capped=sum(x['capped'] for x in observations),
                           close_before_first_box=sum(not x['box_before'] and x['box_after'] for x in observations),
                           multiple_closes=sum(x['close_count']>1 for x in observations),
                           before_correct=sum(x['before_correct'] for x in observations),
                           after_correct=sum(x['after_correct'] for x in observations),
                           corrected_after_close=sum(not x['before_correct'] and x['after_correct'] for x in observations),
                           spoiled_after_close=sum(x['before_correct'] and not x['after_correct'] for x in observations),
                           with_box_both_sides=sum(x['box_before'] and x['box_after'] for x in observations),
                           median_close_pos=float(np.median([x['close_position'] for x in observations])),
                           median_suffix=float(np.median([x['suffix_tokens'] for x in observations])))
        result['arms'][arm] = dict(summary=summary, samples_with_close=observations)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({arm:data['summary'] for arm,data in result['arms'].items()}))
    print(repr(prompt_tails))


if __name__ == '__main__':
    main()
