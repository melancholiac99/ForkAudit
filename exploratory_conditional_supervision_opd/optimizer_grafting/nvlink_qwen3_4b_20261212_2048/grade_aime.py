import re
from functools import lru_cache

from math_verify import parse, verify


@lru_cache(maxsize=4096)
def correct(answer, gold):
    if not answer:
        return False
    integer = r'[+-]?\d+'
    def degrees(value):
        value = str(value).strip()
        for suffix in (r'^\circ', r'^{\circ}', '°'):
            value = value.removesuffix(suffix).strip()
        return value
    answer, gold = degrees(answer), degrees(gold)
    if re.fullmatch(integer, answer) and re.fullmatch(integer, gold):
        return int(answer) == int(gold)
    return bool(verify(parse(f'${gold}$'), parse(f'${answer}$')))
