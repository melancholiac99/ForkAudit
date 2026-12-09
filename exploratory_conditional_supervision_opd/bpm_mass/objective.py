"""Single-rank Hugging Face bindings to the pinned upstream BPM scatter/chain loss."""
import ast
import sys
from argparse import Namespace
from types import SimpleNamespace

import torch

from common import UPSTREAM, design

PIN = 'e3d78a9c222f741dae28d97a43869f8aeaad7a31'
CORE_HASH = '6e2621fb7b685cc48ed4f61b1cbf230005f8e63e11317ae562477fa6cb4d9ec7'


@torch.no_grad()
def redistribute(target, teacher_logits, tids, sids, stats):
    # Exact teacher byte strings are unique. Use log-softmax on their subset
    # to retain the conditional distribution even when absolute A is tiny.
    exact_logits=teacher_logits.index_select(1,tids).float()
    supported=torch.isfinite(exact_logits).any(dim=1,keepdim=True)
    conditional=exact_logits.masked_fill(~supported,0.).softmax(1)
    prior_mass=(exact_logits.logsumexp(1)-teacher_logits.float().logsumexp(1)).exp()
    old=target.index_select(1,sids)
    total=old.sum(1,keepdim=True)
    new=torch.where(supported,conditional*total,old)
    assert torch.isfinite(new).all() and (new>=0).all()
    assert torch.allclose(new.sum(1),total.flatten(),atol=3e-6,rtol=3e-6)
    tv=.5*(new-old).abs().sum(1)
    stats.append(torch.stack([tv.sum(),(tv>.1).sum(),(prior_mass<.01).sum(),
                              tv[prior_mass<.01].sum(),(prior_mass==0).sum(),tv.new_tensor(len(tv))]))
    changed=target.clone()
    changed[:,sids]=new
    return changed


def intervene(args,target,z,rows):
    if args.arm!='Mass':
        return
    selected=[i for i,j in enumerate(rows) if j in args.strict_rows]
    if selected:
        idx=torch.tensor(selected,device=z.device)
        target[idx]=redistribute(target[idx],z[idx],args.exact_tid,args.exact_sid,args.stats)


def core():
    pkg='slime_plugins.bpm.loss'
    src=UPSTREAM/'slime_plugins/bpm/loss/bpm_megatron.py'
    assert design.sha(src)==CORE_HASH
    sys.path.insert(0,str(UPSTREAM))
    # Keep all upstream mathematical functions, replace distributed transport
    # and scalar logging. The only addition inside the objective is this hook.
    source=src.read_text()
    anchor='                    if _spec_pchain is not None:'
    assert source.count(anchor)==1
    source=source.replace(anchor,'                    intervene(args,target_stu,z_c,fast_lrows[s:e])\n'+anchor)
    tree=ast.parse(source)
    omitted={'slime.utils.types','backend.loss_helpers','loss.bpm_loss_utils','bpm_loss_utils',
             'backend.projection','backend.vocab'}
    tree.body=[n for n in tree.body if not isinstance(n,ast.ImportFrom) or n.module not in omitted]
    for node in ast.walk(tree):
        if isinstance(node,ast.FunctionDef):
            node.body=[x for x in node.body if not (isinstance(x,ast.ImportFrom) and x.module=='megatron.core')]
    def rows(hidden,idx,device,dtype):
        return hidden.index_select(0,torch.tensor(idx,device=hidden.device)).to(device=device,dtype=dtype)
    one=SimpleNamespace(get_tensor_model_parallel_world_size=lambda:1,get_context_parallel_world_size=lambda:1,
                        is_pipeline_last_stage=lambda:False)
    g=dict(__name__=pkg+'.hf_core',__package__=pkg,mpu=one,intervene=intervene,
           _to_int_list=lambda v:v.tolist() if torch.is_tensor(v) else list(v),
           _get_bpm_teacher_lm_head=lambda a:a.head,_get_bpm_teacher_tokenizer=lambda a:a.qt,
           _get_bpm_student_tokenizer=lambda a:a.pt,_select_hidden_rows_to_device=rows,
           _get_bpm_local_response_indices=lambda total,response:list(range(response)),
           get_responses=lambda logits,**kw:[(logits,None)])
    exec(compile(tree,str(src),'exec'),g)
    def counts(args,**kw):
        args.last={k:float(v) for k,v in kw.items() if isinstance(v,(float,int))}
    g['_accumulate_bpm_train_metrics']=counts
    return g


class Objective:
    def __init__(self,pt,qt,head,device):
        self.impl=core()
        t,s=design.surfaces()
        route,_=design.routing(t,s)
        tstop=set(design.read(design.TEACHER/'generation_config.json')['eos_token_id'])
        sstop=set(design.read(design.STUDENT/'generation_config.json')['eos_token_id'])
        phi=dict(enumerate(route))
        phi.update({i:pt.eos_token_id for i in tstop})
        exact=[(i,v) for i,v in enumerate(route) if t[i]==s[v]]
        tids,sids=zip(*exact)
        assert len(set(sids))==len(sids)
        self.t,self.s,self.sstop=t,s,sstop
        self.args=Namespace(pt=pt,qt=qt,head=head,exact_tid=torch.tensor(tids,device=device),
             exact_sid=torch.tensor(sids,device=device),calculate_per_token_loss=True,
             bpm_chain_mode='scatter',bpm_beta=.5,opd_diagnostics_mode='off',
             bpm_proj_chunk=64,rollout_max_response_len=2048,_bpm_teacher_stop_ids=tstop,
             _bpm_student_stop_ids=sstop,_bpm_stop_pump_on=True,_bpm_chat_stop_id=32007,
             _bpm_global_maps=(s,t,set(range(32064))-set(s),set(range(head.out_features))-set(t),
                               self.impl['build_student_byte_trie'](s),phi))
        head._opd_vocab_size=len(qt)

    def align(self,reply):
        ids=[i for i in reply if i in self.s]
        content=b''.join(self.s[i] for i in ids)
        try:
            text=content.decode()
        except UnicodeDecodeError:
            return None
        teacher=self.args.qt.encode(text,add_special_tokens=False)
        if any(i not in self.t for i in teacher):
            return None
        rendered = b''.join(self.t[i] for i in teacher)
        if rendered != content:
            normalizer = self.args.qt.backend_tokenizer.normalizer
            if normalizer is not None and normalizer.normalize_str(text).encode() == rendered:
                # Native teacher normalization changed the byte stream. This
                # response cannot supply a common-byte BPM target.
                return None
            raise ValueError('Teacher token byte surfaces differ from its normalized input')
        tp=design.positions(teacher,self.t)
        strict={j:tp[span] for span,j in design.positions(ids,self.s).items()
                if span in tp and self.s[ids[j]].strip(b' \t')}
        original=[j for j,i in enumerate(reply) if i in self.s]
        return teacher,{original[j]:k for j,k in strict.items()}

    def loss(self,arm,z,reply,teacher_ids,h,strict):
        a=self.args
        if arm=='Strict':
            if not strict:
                return z.sum()*0,0
            ix,jx=zip(*strict.items())
            sl=z[list(ix)].float().index_select(1,a.exact_sid)
            val,idx=sl.topk(16,dim=-1)
            # Compute the teacher normalization solely on the student's shared top 16.
            with torch.no_grad():
                tl=a.head(h[list(jx)]).to(z.device).float().gather(1,a.exact_tid[idx])
            lp=val.log_softmax(-1)
            return (lp.exp()*(lp-tl.log_softmax(-1))).sum(),len(ix)
        a.arm,a.strict_rows,a.stats=arm,strict,[]
        batch=dict(teacher_hidden_states=[h],teacher_token_ids=[[0]+teacher_ids],
                   unconcat_tokens=[reply],response_lengths=[len(reply)],total_lengths=[len(reply)])
        loss,_=self.impl['bpm_core_loss_function'](a,batch,z,None,None)
        return loss,int(a.last['total_local_rows'])
