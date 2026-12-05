"""Fetch pinned upstream blobs, validating each against HF tree metadata."""
import concurrent.futures
import hashlib
import os
from pathlib import Path
import subprocess
import requests

ROOT = Path(os.environ.get("SELFRL_ROOT","/mnt/data3/ForkAudit/fork-branched-opd/selfrl-opd"))
PINS = {
    "student": ("models","deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B","ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"),
    "teacher": ("models","hbx/JustRL-DeepSeek-1.5B","0637e4096c789c67f9eecbe8355e0bdeddede1c2"),
    "data": ("datasets","BytedTsinghua-SIA/DAPO-Math-17k","65877096c24ffa7abc4e4fa5edb95cf3413a5674"),
}

def fetch(job):
    arm, repo, revision, kind, entry = job
    name = entry["path"]
    dest = ROOT/arm/name
    dest.parent.mkdir(parents=True,exist_ok=True)
    partial = dest.with_suffix(dest.suffix+".partial")
    if not dest.exists():
        for host in ("huggingface.co","hf-mirror.com"):
            url = f"https://{host}/" + ("datasets/" if kind=="datasets" else "") + f"{repo}/resolve/{revision}/{name}?download=true"
            proc = subprocess.run(["curl","-fsSL","--connect-timeout","10","--speed-time","45","--speed-limit","2048","--retry","2","-C","-","-o",str(partial),url])
            if proc.returncode == 0 and partial.stat().st_size == entry["size"]:
                break
        else:
            raise IOError(name)
    path = dest if dest.exists() else partial
    lfs = entry.get("lfs",{})
    h = hashlib.sha256() if lfs else hashlib.sha1(f"blob {entry['size']}\0".encode())
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""): h.update(b)
    assert path.stat().st_size==entry["size"] and h.hexdigest()==(lfs.get("oid") or entry["oid"]),name
    if path==partial: partial.replace(dest)
    print(arm,name,entry["size"],h.hexdigest(),flush=True)

if __name__=="__main__":
    jobs=[]
    for arm,(kind,repo,rev) in PINS.items():
        listing=requests.get(f"https://huggingface.co/api/{kind}/{repo}/tree/{rev}",params={"recursive":"true"},timeout=30)
        listing.raise_for_status()
        for e in listing.json():
            if e['type']=='file' and e['path'].endswith((".safetensors",".json",".parquet")):
                jobs.append((arm,repo,rev,kind,e))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool: list(pool.map(fetch,jobs))
