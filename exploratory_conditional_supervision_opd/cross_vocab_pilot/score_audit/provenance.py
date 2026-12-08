"""Write hashes for the code, local evidence and compact public replay evidence."""
import gzip
import importlib.metadata
import platform
from shared import *

def main():
    replay=read(DATA/'replay_rows.json')
    compact=''.join(json.dumps(z,separators=(',',':'))+'\n' for z in replay).encode()
    (HERE/'replay.jsonl.gz').write_bytes(gzip.compress(compact,mtime=0))
    assert gzip.decompress((HERE/'replay.jsonl.gz').read_bytes())==compact
    for name in ('scores.json','design.json','replay_rows.json','supplement_scores.json','supplement_design.json'):
        assert (DATA/name).exists()
    save(HERE/'provenance.json',dict(pilot='02158a7ff150c3378123d03dc0a674cb8f8c8b3b',
        seed=42,python=platform.python_version(),versions={k:importlib.metadata.version(k)
             for k in ['torch','transformers','numpy','scipy','pyarrow']},
        code={p.name:digest(p) for p in sorted(HERE.glob('*.py'))},
        evidence={p.name:digest(p) for p in sorted(DATA.glob('*.json*')) if p.is_file()},
        public_evidence={p.name:digest(p) for p in sorted(HERE.glob('*.gz'))}))
if __name__=='__main__':main()
