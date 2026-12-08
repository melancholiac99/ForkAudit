import platform
import subprocess

import torch
import transformers

from design import ARCHIVE, DATA, HERE, MATH, STUDENT, TEACHER, read, save, sha

if __name__ == '__main__':
    checks = {}
    for path,ref in ((STUDENT,HERE.parent/'cross_vocab_pilot/teacher_manifest.json'),
                     (TEACHER,TEACHER/'download-verified.json')):
        manifest = read(ref)
        files = sorted({p.name for p in path.glob('model-*.safetensors')} |
                       {'config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json'})
        assert files and all(sha(path/f) == manifest[f] for f in files)
        checks[path.name] = {f:manifest[f] for f in files}
    save(HERE/'provenance.json',dict(worktree_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,
         cpu=platform.machine(),dtype='FP32 forward and backward, FP64 divergence and sums',
         seed=42,archive=sha(ARCHIVE),questions=sha(MATH),design=sha(DATA/'rows.json'),verified_models=checks))
