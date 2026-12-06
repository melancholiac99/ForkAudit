"""Verify the local Oat snapshot against the pinned Hugging Face API manifest."""
import hashlib
import json
from pathlib import Path
D=Path(__file__).resolve().parent
root=Path('/mnt/data3/ForkAudit/models/Oat-Zero-1.5B')
m=json.loads((root/'metadata.json').read_text())
assert m['sha']=='a98e477854071157a450e57dd45fd0684b6fa38a'
files={}
for row in m['siblings']:
    n=row['rfilename']
    if n=='.gitattributes':continue
    p=root/n
    assert p.stat().st_size==row['size']
    with p.open('rb') as fp:
        sha=hashlib.file_digest(fp,'sha256').hexdigest()
    if 'lfs' in row:assert row['lfs']['sha256']==sha
    else:
        b=p.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==row['blobId']
    files[n]=dict(sha256=sha,bytes=row['size'])
(D/'model_manifest.json').write_text(json.dumps(dict(repo='sail/Qwen2.5-Math-1.5B-Oat-Zero',revision=m['sha'],path=str(root),files=files),indent=1)+'\n')
