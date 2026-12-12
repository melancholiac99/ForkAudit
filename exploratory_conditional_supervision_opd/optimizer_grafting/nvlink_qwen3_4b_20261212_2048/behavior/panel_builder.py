"""Freeze candidate continuations before scoring any optimizer updates."""
import ast
from fractions import Fraction
import operator

import sympy
from pathlib import Path
import hashlib
import json
import re

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = Path("/dev/shm/forkaudit-scale/Qwen3-4B")
PANEL = ROOT / "panel.json"
PHRASES = {
    "submit": [r"\boxed{", "The final answer is", "Therefore, the answer is"],
    "verify": ["Let's check", "To verify", "Let's verify"],
    "search": ["Let's reconsider", "Let's try another approach", "Alternatively,"],
}
EQUATION = re.compile(
    r"(?:^|[\s(])(?P<a>\d{1,5})\s*(?P<op>[+*/-]|\\times|\\cdot|\\div)"
    r"\s*(?P<b>\d{1,5})\s*=(?P<space>\s*)(?P<c>-?\d{1,7})(?P<tail>\s*)$"
)
MATH = re.compile(r"\$\$([^$]+)\$\$|\$([^$\n]+)\$|\\\[([\s\S]*?)\\\]|\\\(([^\n]*?)\\\)")

def arithmetic(a, op, b):
    if op == "+": return a + b
    if op == "-": return a - b
    if op in ("*", r"\times", r"\cdot"): return a * b
    return Fraction(a,b) if b else None

def symbolic(text):
    """Parse only small real rational expressions. No evaluation of arbitrary code."""
    expr = text.strip()
    expr = re.sub(r'\\(?:left|right|,|!|;)', '', expr)
    previous = None
    while previous != expr:
        previous = expr
        expr = re.sub(r'\\(?:frac|dfrac|tfrac)\s*\{([^{}]+)\}\s*\{([^{}]+)\}', r'((\1)/(\2))', expr)
    expr = expr.replace(r'\cdot', '*').replace(r'\times', '*').replace(r'\div', '/')
    expr = expr.replace('^', '**').replace('{','(').replace('}',')')
    expr = re.sub(r'\s+', '', expr)
    if not re.fullmatch(r'[0-9a-z()+*/-]{1,100}', expr):
        raise ValueError(text)
    expr = re.sub(r'(?<=\d)(?=[a-z(])|(?<=[a-z)])(?=[a-z0-9(])', '*', expr)
    binaries = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mult:operator.mul, ast.Div:operator.truediv, ast.Pow:operator.pow}
    def visit(node):
        if isinstance(node,ast.Constant) and type(node.value) is int and abs(node.value)<1_000_000:
            return sympy.Integer(node.value)
        if isinstance(node,ast.Name) and len(node.id)==1:
            return sympy.Symbol(node.id, real=True)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            return visit(node.operand) * (-1 if isinstance(node.op,ast.USub) else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in binaries:
            left,right=visit(node.left),visit(node.right)
            if isinstance(node.op, ast.Pow) and (not right.is_Integer or abs(right)>10):
                raise ValueError(text)
            return binaries[type(node.op)](left,right)
        raise ValueError(text)
    return visit(ast.parse(expr,mode='eval').body)

def exact_zero(expr):
    return expr.is_finite is not False and bool(sympy.cancel(expr)==0)

def build():
    tok = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    panel = json.loads(PANEL.read_text())
    result = []
    encode = lambda text: tok.encode(text, add_special_tokens=False)
    phrase_ids = {key:[encode(s) for s in items] for key,items in PHRASES.items()}
    phrase_ids["eos"] = [[151645], [151643]]
    all_options = [x for opts in phrase_ids.values() for x in opts]
    assert all(a[:len(b)] != b for i,a in enumerate(all_options) for j,b in enumerate(all_options) if i != j)
    for i, row in enumerate(panel):
        answer = list(row["answer"])
        text = tok.decode(answer, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        first_box = text.find(r"\boxed{")
        endpoint = first_box if first_box >= 0 else len(text)
        boundaries = [m.end() for m in re.finditer(r"\n\n+", text[:endpoint]) if m.end() >= 160]
        valid = []
        for p in boundaries:
            prefix = encode(text[:p])
            if prefix == answer[:len(prefix)]:
                valid.append((p,len(prefix)))
        if valid:
            used = set()
            for ratio in (.25,.5,.75):
                p,n = min(valid, key=lambda v: abs(v[0] - ratio*endpoint))
                if n in used:
                    continue
                used.add(n)
                result.append(dict(index=i,qid=row["qid"],family="behavior",prefix=row["prompt"]+answer[:n],
                                   response_tokens=n,relative_position=round(p/endpoint,4),options=phrase_ids))
        candidates = []
        seen = set()
        for math in MATH.finditer(text,0,endpoint):
            group = next(n for n,x in enumerate(math.groups(),1) if x is not None)
            expr = math[group]
            if "=" in expr.partition("=")[2]:
                continue
            m = EQUATION.search(expr)
            if not m:
                continue
            a,b,c = (int(m[x]) for x in ("a","b","c"))
            op = m["op"]
            claim = (a,op,b)
            if claim in seen or arithmetic(a,op,b) != c:
                continue
            seen.add(claim)
            cut = math.start(group)+m.start("space")
            prefix = encode(text[:cut])
            if len(prefix)<30 or prefix != answer[:len(prefix)]:
                continue
            closing = text[math.end(group):math.end()]
            continuation = lambda n: encode(m["space"]+str(n)+m["tail"]+closing)
            true = continuation(c)
            distractors = [continuation(v) for v in (c-1,c+1,c-2,c+2)
                           if len(str(v)) == len(m["c"]) and v != c]
            matched = [x for x in distractors if len(x)==len(true) and x!=true]
            if len(matched)<2 or encode(text[:math.end()]) != prefix+true:
                continue
            candidates.append(dict(index=i,qid=row["qid"],family="arithmetic",prefix=row["prompt"]+prefix,
                                   response_tokens=len(prefix),equation=[a,op,b,c],options={"correct":[true],"incorrect":matched[:2]}))
        symbolic_rows = []
        for math in MATH.finditer(text,0,endpoint):
            group = next(n for n,x in enumerate(math.groups(),1) if x is not None)
            expr = math[group]
            if expr.count("=")!=1:
                continue
            left,right=expr.split("=")
            if not re.search(r'\d',right) or (left.strip(),right.strip()) in seen:
                continue
            try:
                l,r=symbolic(left),symbolic(right)
                if not exact_zero(l-r):
                    continue
            except (ValueError,SyntaxError,TypeError,ZeroDivisionError):
                continue
            seen.add((left.strip(),right.strip()))
            cut=math.start(group)+len(left)+1
            prefix=encode(text[:cut])
            closing=text[math.end(group):math.end()]
            true_full=encode(text[:math.end()])
            if true_full!=answer[:len(true_full)]:
                continue
            full_distractors=[]
            for m in re.finditer(r'\d+',right):
                for delta in (-1,1):
                    altered=int(m[0])+delta
                    if altered<0 or len(str(altered))!=len(m[0]):
                        continue
                    wrong=right[:m.start()]+str(altered)+right[m.end():]
                    try:
                        w=symbolic(wrong)
                        if w.is_finite is False or exact_zero(w-r):
                            continue
                    except (ValueError,SyntaxError,TypeError,ZeroDivisionError):
                        continue
                    ids=encode(text[:cut]+wrong+closing)
                    if len(ids)==len(true_full) and ids!=true_full and ids not in full_distractors:
                        full_distractors.append(ids)
            if len(full_distractors)>=2:
                paired=full_distractors[:2]
                common=next((j for j,(a,b,c) in enumerate(zip(true_full,*paired)) if not a==b==c),len(true_full))
                clip=min(common,len(prefix))
                if clip<30 or len(prefix)-clip>2:
                    continue
                options={"correct":[true_full[clip:]],"incorrect":[x[clip:] for x in paired]}
                assert len({len(x) for xs in options.values() for x in xs})==1
                symbolic_rows.append(dict(index=i,qid=row["qid"],family="arithmetic",
                                         subtype="symbolic" if l.free_symbols else "numeric_compound",
                                         prefix=row["prompt"]+true_full[:clip],response_tokens=clip,
                                         equation=[left,right],options=options))
        for row in candidates: row["subtype"]="numeric"
        result.extend(candidates[:3]+symbolic_rows[:3])
    out = dict(panel_sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(),phrases=PHRASES,rows=result)
    (ROOT/"behavior/probes.json").write_text(json.dumps(out,ensure_ascii=False)+"\n")
    for family in ("behavior","arithmetic"):
        rows=[x for x in result if x["family"]==family]
        print(family,len(rows),len({x["qid"] for x in rows}))
    return result

if __name__ == "__main__":
    build()
