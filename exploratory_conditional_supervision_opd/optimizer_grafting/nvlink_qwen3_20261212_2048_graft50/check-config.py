import sys
from pathlib import Path
import yaml

before, configured, checkpoint = (Path(arg) for arg in sys.argv[1:])
old, new = (yaml.safe_load(path.read_text()) for path in (before, configured))


def entries(obj, prefix=""):
    for key, value in obj.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from entries(value, f"{name}.")
        else:
            yield name, value


a, b = (dict(entries(config)) for config in (old, new))
allowed = {
    "actor_rollout_ref.model.path",
    "critic.model.tokenizer_path",
    "trainer.default_local_dir",
    "trainer.resume_mode",
    "trainer.resume_from_path",
    "trainer.save_freq",
    "trainer.total_training_steps",
    "trainer.validation_data_dir",
    "ray_kwargs.ray_init._temp_dir",
}
changed = {key for key in a.keys() | b.keys() if a.get(key) != b.get(key)}
unexpected = {key: (a.get(key), b.get(key)) for key in changed - allowed}
assert not unexpected, unexpected
for key in ("actor_rollout_ref.model.path", "critic.model.tokenizer_path"):
    if a[key] != b[key]:
        assert Path(a[key]).name == "Qwen3-1.7B-pinned"
        assert Path(b[key]).name == "Qwen3-1.7B-boot"
        for filename in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
            assert (Path(a[key])/filename).read_bytes() == (Path(b[key])/filename).read_bytes()
assert b["trainer.resume_from_path"] == str(checkpoint)
assert b["trainer.resume_mode"] == "resume_path"
assert b["trainer.total_training_steps"] == 50 and b["data.max_response_length"] == 2048
assert b["trainer.n_gpus_per_node"] == 4
print(f"{configured.parent.name}: verified continuation; changed fields: {sorted(changed)}", flush=True)
