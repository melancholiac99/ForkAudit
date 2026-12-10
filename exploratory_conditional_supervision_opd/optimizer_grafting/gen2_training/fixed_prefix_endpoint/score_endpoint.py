"""Use the common-prefix curve scorer unchanged on step-50 exports."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import torch

HERE = Path(__file__).resolve().parent
ONPOLICY = HERE.parents[1]/'input_geometry/onpolicy'
sys.path.insert(0, str(ONPOLICY))
from curve import BASE, load_net, score

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('arms', nargs='+', choices=['fixed','budget','adam'])
    parser.add_argument('--adam-export',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    panel = BASE.parents[1]/'conditional-feedback/diagnostic.pt'
    bank = torch.load(panel, map_location='cpu')
    comparator = ONPOLICY/'learning_curve/curve-50.json'
    graft = json.loads(comparator.read_text())['graft']
    assert [str(v['qid']) for v in bank] == [v['qid'] for v in graft]
    student,teacher = [load_net(p,'cpu') for p in (BASE, BASE.parent/'teacher')]
    for arm in args.arms:
        if arm=='adam':
            root = BASE.parents[1]/'short-prefix-opd'
            export = args.adam_export or root/'export50'
            label = 'short50'
        else:
            root = Path('/mnt/data5/ForkAudit/gen2-training')/arm
            export = root/'export'
            label = arm
        sha = digest(export/'model.safetensors')
        receipt = root/'evaluation'/label/'aime25/0.jsonl.receipt.json'
        assert sha == json.loads(receipt.read_text())['weight_files']['model.safetensors']
        net = load_net(export,'cpu')
        rows = score(net,student,teacher,bank)
        del net
        assert [v['qid'] for v in rows]==[v['qid'] for v in graft]
        data = dict(step=50,arm=arm,weight_sha256=sha,panel_sha256=digest(panel),
                    reference_sha256=digest(comparator),rows=rows)
        tmp = HERE/f'{arm}.tmp'
        tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        tmp.replace(HERE/f'{arm}.json')
        print(arm,'scored',len(rows),flush=True)
if __name__=='__main__':
    main()
