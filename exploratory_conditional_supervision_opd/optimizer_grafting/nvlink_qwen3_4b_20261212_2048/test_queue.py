import tempfile,os,sys,types
from pathlib import Path
from types import SimpleNamespace as NS
class Fake:
    calls=[]
    def __init__(self,**kw):
        assert kw['max_num_seqs']==40 and kw['max_model_len']<=40960
        self.llm_engine=self
    def step(self):return self.outputs
    def generate(self,prompts,params):
        self.calls.append(len(params))
        self.outputs=[]
        for p,x in zip(prompts,params,strict=True):
            assert (x.n,x.max_tokens,x.top_p,x.temperature,x.top_k)==(12,38912,.95,.7,-1)
            self.outputs.append(NS(finished=True,prompt_token_ids=p['prompt_token_ids'],outputs=[
                NS(index=i,text=r'\boxed{21}',finish_reason='stop',token_ids=[1,2,3]) for i in range(12)]))
        return self.step()
sys.modules['vllm']=NS(LLM=Fake,SamplingParams=NS)
with tempfile.TemporaryDirectory() as d:
    os.environ.update(SCALE_EVAL_DIR=d,FORKAUDIT_EVAL_MODEL='/dev/shm/forkaudit-scale/Qwen3-4B')
    import aime,metrics
    os.environ['JOURNAL_QUESTIONS']='1'
    aime.main('test',0)
    del os.environ['JOURNAL_QUESTIONS']
    os.environ['EARLY_QUESTIONS']='10'
    aime.main('test',0)
    del os.environ['EARLY_QUESTIONS']
    for f in Path(d).glob('*.gz'):f.unlink()
    aime.main('test',0)
    aime.main('test',1)
    aime.main('test',1)
    assert Fake.calls==[1,9,20,30]
    assert metrics.panel(Path(d),'test')[0]['total']==720
    print('PASS: 60 questions, 720 distinct sample keys, no duplicate questions on restart')
