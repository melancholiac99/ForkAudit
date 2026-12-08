import hashlib
import importlib.metadata
import json

import torch

from data import HERE,MODEL,VOL,save


def main():
    path=MODEL/'model.safetensors'
    with path.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    folder=VOL/'conditional-supervision/C/formal'
    with (folder/'feedback.jsonl').open() as f:
        first=json.loads(f.readline())
    assert first['states']==129979 and first['step']==1
    save(HERE/'environment.json',dict(model=str(path),model_sha256=digest,device=torch.cuda.get_device_name(),
        packages={k:importlib.metadata.version(k) for k in ('torch','transformers','numpy')},
        formal_C_first_feedback=first,source_commit='55a6d371a63a8212f0ea4b2c4bc6f092ae159286'))


if __name__=='__main__':main()
