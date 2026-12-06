All five original JSON files are stored in the split gzip archive. Run from the experiment directory.

```sh
cat archive/rollouts.tar.gz.part-* > /tmp/independent-rollouts.tar.gz
test "$(sha256sum /tmp/independent-rollouts.tar.gz | cut -d' ' -f1)" = "$(cat archive/sha256)"
tar xzf /tmp/independent-rollouts.tar.gz
```
