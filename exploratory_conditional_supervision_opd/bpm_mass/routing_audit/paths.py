"""Check canonical student tokens for the teacher's top text at replayed old-pair reversals."""
from pathlib import Path
import json
import sys

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import STUDENT, design


def main():
    tokenizer = AutoTokenizer.from_pretrained(STUDENT, local_files_only=True)
    _, surfaces = design.surfaces()
    rows = {row['id']: row for row in design.read(design.DATA / 'rows.json')}
    records = []
    for item in design.read(HERE / 'replay.json'):
        bpm = item['BPM']['final_top']
        mass = item['Mass']['final_top']
        if bpm == mass:
            continue
        row = rows[item['id']]
        prefix = row['s'][:row['ns'] + item['index']]
        text = tokenizer.decode(prefix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        joined = tokenizer.encode(text + item['teacher_top'], add_special_tokens=False)
        standalone = tokenizer.encode(text, add_special_tokens=False)
        stable = joined[:len(prefix)] == prefix
        emitted = [surfaces[i].decode(errors='backslashreplace') for i in joined[len(prefix):]] if stable else []
        records.append(dict(id=item['id'], index=item['index'], teacher=item['teacher_top'],
                            bpm=surfaces[bpm].decode(), mass=surfaces[mass].decode(),
                            prefix_roundtrip=standalone == prefix, committed_prefix_preserved=stable,
                            student_pieces=emitted, post_tv=item['post_tv']))
    design.save(HERE / 'paths.json', records)


if __name__ == '__main__':
    main()
