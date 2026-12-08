"""Recover the historical A25 batch once, using its original driver and five digests."""
import json
import shutil

from runtime_common import HERE, ROOT, VOL, execute, prepare, replace_once, sha


def main():
    target = ROOT / 'capture-A25'
    if (target / 'batch.pt').is_file():
        return
    if (target / 'rollout_started').exists():
        raise RuntimeError('A25 replay already started. Inspect capture and hashes before another decoding.')
    run, backend, cmd = prepare('A25', 'capture-A25')
    manifest = json.loads((HERE.parents[1] / 'exploratory_short_prefix_opd/checkpoint_manifest.json').read_text())
    for path, digest in manifest['model_shards']['25'].items():
        assert sha(path) == digest
    expected = VOL / 'functional-only/A25/expected_batch.json'
    shutil.copyfile(expected, run / 'expected_batch.json')
    driver = backend / 'verl/trainer/ppo/ray_trainer.py'
    src = replace_once(driver.read_text(), '                            from diagnostic import attach',
                       '                            from historical import attach')
    old = f"reward_tensor = attach(batch,reward_tensor,'{VOL}/functional-only/A25')"
    new = f"""attach(batch,reward_tensor,{str(run)!r})
                            keys = ('input_ids','responses','position_ids','attention_mask','response_mask',
                                    'student_top_k_ids','old_log_probs','student_top_k_log_probs','teacher_on_student_log_probs')
                            torch.save({{k: batch.batch[k].cpu() for k in keys}}, {str(run/'batch.partial')!r})
                            os.replace({str(run/'batch.partial')!r}, {str(run/'batch.pt')!r})
                            return"""
    driver.write_text(replace_once(replace_once(src, old, new),
        '                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch_output)',
        f"                            open({str(run/'rollout_started')!r}, 'x').close()\n"
        '                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch_output)'))
    execute(run, backend, cmd)
    assert (run / 'batch.pt').is_file()


if __name__ == '__main__':
    main()
