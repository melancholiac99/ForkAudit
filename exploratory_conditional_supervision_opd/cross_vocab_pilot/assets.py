"""Fetch the pinned Phi teacher, verify every file, and keep weights on the data disk."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time

import requests

HERE = Path(__file__).resolve().parent
STORE = Path(os.getenv('CROSS_VOCAB_STORE', '/mnt/data4/ForkAudit/cross-vocab-pilot'))
TEACHER = STORE / 'Phi-3.5-mini-instruct'
REPO = 'LLM-Research/Phi-3.5-mini-instruct'
API = f'https://modelscope.cn/api/v1/models/{REPO}/repo'
REV = '587caa7dcc3598f0660243d04c17d8c24bbb1e0e'


def fetch(item):
    name, digest = item['Name'], item['Sha256']
    dest = TEACHER / name
    url = f'https://modelscope.cn/{REPO}/resolve/{REV}/{name}'
    if dest.exists() and dest.stat().st_size == item['Size']:
        with dest.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() == digest:
                return
    tmp = dest.with_suffix(dest.suffix + '.partial')
    for attempt in range(4):
        try:
            h = hashlib.sha256()
            with requests.get(url, stream=True, timeout=(15, 90)) as r:
                r.raise_for_status()
                with tmp.open('wb') as f:
                    for chunk in r.iter_content(2**20):
                        f.write(chunk)
                        h.update(chunk)
            assert h.hexdigest() == digest and tmp.stat().st_size == item['Size'], name
            tmp.replace(dest)
            print(name, dest.stat().st_size, flush=True)
            return
        except (requests.RequestException, AssertionError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def main():
    TEACHER.mkdir(parents=True, exist_ok=True)
    r = requests.get(API + '/files', params={'Revision': REV}, timeout=30)
    r.raise_for_status()
    files = [x for x in r.json()['Data']['Files'] if x['Name'].endswith(('.safetensors','.json','.model'))]
    assert any(x['Name'].endswith('.safetensors') for x in files)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, files))
    (HERE/'teacher_manifest.json').write_text(json.dumps({x['Name']: x['Sha256'] for x in files},indent=2)+'\n')


if __name__ == '__main__':
    main()
