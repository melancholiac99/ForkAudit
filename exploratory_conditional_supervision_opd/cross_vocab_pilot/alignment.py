"""Native teacher encoding at a non-initial position, with lossless boundary checks."""
from functools import lru_cache


class SpanCodec:
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.anchor = self.encode('\n')
        self.special = set(tokenizer.all_special_ids)

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids):
        return self.tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)

    @lru_cache(maxsize=4096)
    def native(self, text):
        ids = self.encode('\n'+text)
        if (ids[:len(self.anchor)]==self.anchor and not self.special.intersection(ids)
                and self.decode(ids)=='\n'+text):
            return tuple(ids[len(self.anchor):])
        return None
