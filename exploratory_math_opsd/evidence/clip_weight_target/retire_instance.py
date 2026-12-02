"""Bind the current machine once and return only after verifying the final remote tree."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0,'/usr/local/lib/forkaudit-zx')
from client import call

HERE=Path(__file__).resolve().parent
WORK=Path('/mnt/data3/ForkAudit/fork-branched-opd/clip-weight-target')
MOUNTS=('/mnt/data','/mnt/data2','/mnt/data3','/mnt/data3/ForkAudit/fork-branched-opd')

def binding():
    boot=int(next(line.split()[1] for line in open('/proc/stat') if line.startswith('btime ')))
    matches=[]
    for row in call('get_instance_list',page=1,page_size=100)['list']:
        if row['Status']!=1:continue
        d=call('get_instance_detail',instance_name=row['Container_name'])
        if (abs(d['Ctime']-boot)<180 and d['Cpu_num']==os.cpu_count() and d['Gpu_num']==2
                and d['ContainerType']=='kvm' and d['Gpu_type']=='NVIDIA A100-SXM4-40GB'):
            matches.append(d)
    assert len(matches)==1
    d=matches[0]
    assert d['DueMode']==1 and d['IsSaveDiskState']
    disks=[subprocess.check_output(['findmnt','-nr','-o','UUID','--mountpoint',m],text=True).strip() for m in MOUNTS]
    assert all(disks) and len(set(disks))==4
    return dict(id=d['Id'],name=d['Container_name'],machine=Path('/sys/class/dmi/id/product_uuid').read_text().strip(),
                boot=boot,disks=disks)

def write_once(p,x):
    with p.open('x') as f:
        json.dump(x,f);f.flush();os.fsync(f.fileno())
    os.sync()

def retire(action):
    identity=binding()
    bound=WORK/'billing-binding.json'
    if action=='bind' and not bound.exists():write_once(bound,identity)
    assert json.loads(bound.read_text())==identity
    if action=='bind':
        print('Bound active retained-disk KVM',identity['id']);return
    assert action=='release'
    receipt=json.loads((WORK/'delivery.json').read_text())
    commit=receipt['commit']
    def git(*args):return subprocess.check_output(['git','-C',HERE,*args],text=True,timeout=180).strip()
    git('fetch','-q','origin','refs/heads/credit-grok')
    git('merge-base','--is-ancestor',commit,'FETCH_HEAD')
    prefix=git('rev-parse','--show-prefix')
    for f,h in receipt['blobs'].items():
        assert git('rev-parse',commit+':'+prefix+f)==h==git('hash-object',f)
    assert 'FinalRefundMoney' in call('stop_instance_with_refund_query_price',instance_name=identity['name'])
    for p in (*MOUNTS,'/'):subprocess.run(['sync','-f',p],check=True)
    intent=WORK/'release-intent.json'
    if not intent.exists():write_once(intent,dict(commit=commit,machine=identity['id'],release_disk='0'))
    assert json.loads(intent.read_text())==dict(commit=commit,machine=identity['id'],release_disk='0')
    call('stop_instance_with_refund',instance_name=identity['name'],release_disk='0',ignore_server_offline_error='0')
    if not (WORK/'release-accepted.json').exists():write_once(WORK/'release-accepted.json',dict(commit=commit,accepted=True))

if __name__=='__main__':retire(sys.argv[1])
