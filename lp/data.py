"""Nested modular arithmetic: trees, operands, serialization, splits and batches.

Every expression is a full binary tree. Internal nodes hold +, - or x, leaves hold
operands in Z_p. Depth is the number of operator levels on the longest root-to-leaf
path (a leaf has depth 0). N is the number of operators.

Two operand samplers:
  uniform  every leaf is uniform in Z_p (training).
  noabs    no multiplication has a zero operand. With p prime, every operand then
           changes the answer when it changes (tests). Values are drawn from the root
           down, so the answer is uniform given the root operator.

Two serializations:
  infix    fully parenthesized, "( L op R )", 4N + 1 tokens.
  postfix  "L R op", 2N + 1 tokens (the format of Guilhot et al., 2026).

Every example starts with a CLS token at position 0.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

import torch

PAD, CLS, LP, RP, ADD, SUB, MUL, MASK = range(8)
DIGIT0 = 8
OP_TOKENS = (ADD, SUB, MUL)
OP_SYMBOL = {ADD: "+", SUB: "-", MUL: "*"}


def vocab_size(p: int) -> int:
    return DIGIT0 + p


def is_digit(tok: int) -> bool:
    return tok >= DIGIT0


def apply_op(op: int, a: int, b: int, p: int) -> int:
    if op == ADD:
        return (a + b) % p
    if op == SUB:
        return (a - b) % p
    if op == MUL:
        return (a * b) % p
    raise ValueError(op)


# ---------------------------------------------------------------- trees

class Node:
    __slots__ = ("op", "left", "right", "value")

    def __init__(self, op=None, left=None, right=None):
        self.op, self.left, self.right, self.value = op, left, right, None

    @property
    def is_leaf(self) -> bool:
        return self.op is None

    def depth(self) -> int:
        return 0 if self.is_leaf else 1 + max(self.left.depth(), self.right.depth())

    def n_ops(self) -> int:
        return 0 if self.is_leaf else 1 + self.left.n_ops() + self.right.n_ops()

    def leaves(self):
        if self.is_leaf:
            yield self
        else:
            yield from self.left.leaves()
            yield from self.right.leaves()

    def copy_shape(self) -> "Node":
        if self.is_leaf:
            return Node()
        return Node(self.op, self.left.copy_shape(), self.right.copy_shape())


def feasible(d: int, n: int) -> bool:
    """Can a tree of depth exactly d have exactly n operators?"""
    if d == 0:
        return n == 0
    return d <= n <= (1 << d) - 1


def n_range(d: int, n_min: int, n_max: int):
    lo, hi = max(d, n_min), min((1 << d) - 1, n_max)
    return (lo, hi) if lo <= hi else None


def sample_random_shape(rng: random.Random, d: int, n: int) -> Node:
    """Tree with depth exactly d and exactly n operators.

    One child has depth d - 1. The other has depth k in 0..d-1. The pair
    (k, size of the second child) is drawn uniformly from the feasible pairs, and
    the deep child goes left or right with probability 1/2. Operators are uniform.
    """
    if not feasible(d, n):
        raise ValueError(f"no tree with depth {d} and {n} operators")
    if d == 0:
        return Node()
    options = []
    for k in range(d):
        hi2 = min((1 << k) - 1, n - d)  # the deep child needs at least d - 1 operators
        for n2 in range(k, hi2 + 1):
            n1 = n - 1 - n2
            if feasible(d - 1, n1) and feasible(k, n2):
                options.append((k, n2, n1))
    k, n2, n1 = rng.choice(options)
    deep = sample_random_shape(rng, d - 1, n1)
    other = sample_random_shape(rng, k, n2)
    op = rng.choice(OP_TOKENS)
    return Node(op, deep, other) if rng.random() < 0.5 else Node(op, other, deep)


def sample_november_shape(rng: random.Random, d: int) -> Node:
    """The November sampler: one child has depth d - 1, the other a depth drawn
    uniformly from 0..d-1, recursively, with no bound on size."""
    if d == 0:
        return Node()
    deep = sample_november_shape(rng, d - 1)
    other = sample_november_shape(rng, rng.randrange(d))
    op = rng.choice(OP_TOKENS)
    return Node(op, deep, other) if rng.random() < 0.5 else Node(op, other, deep)


def sample_named_shape(rng: random.Random, d: int, shape: str) -> Node:
    if d == 0:
        return Node()
    op = rng.choice(OP_TOKENS)
    if shape == "left_chain":
        return Node(op, sample_named_shape(rng, d - 1, shape), Node())
    if shape == "right_chain":
        return Node(op, Node(), sample_named_shape(rng, d - 1, shape))
    if shape == "complete":
        return Node(op, sample_named_shape(rng, d - 1, shape), sample_named_shape(rng, d - 1, shape))
    raise ValueError(shape)


# ---------------------------------------------------------------- operands

def assign_uniform(rng: random.Random, node: Node, p: int) -> int:
    if node.is_leaf:
        node.value = rng.randrange(p)
    else:
        a = assign_uniform(rng, node.left, p)
        b = assign_uniform(rng, node.right, p)
        node.value = apply_op(node.op, a, b, p)
    return node.value


def assign_noabs(rng: random.Random, node: Node, p: int, y: int | None = None) -> int:
    """Top-down sampler with no zero operand under any multiplication (p prime)."""
    if y is None:
        y = rng.randrange(1, p) if node.op == MUL else rng.randrange(p)
    if node.op == MUL and y == 0:
        raise AssertionError("a product of nonzero values mod a prime is nonzero")
    node.value = y
    if node.is_leaf:
        return y

    def allowed(child):
        return range(1, p) if (node.op == MUL or child.op == MUL) else range(p)

    right_ok = set(allowed(node.right))
    cands = []
    for a in allowed(node.left):
        if node.op == ADD:
            b = (y - a) % p
        elif node.op == SUB:
            b = (a - y) % p
        else:
            b = (y * pow(a, -1, p)) % p
        if b in right_ok:
            cands.append((a, b))
    a, b = rng.choice(cands)
    assign_noabs(rng, node.left, p, a)
    assign_noabs(rng, node.right, p, b)
    return y


def evaluate(node: Node, p: int) -> int:
    if node.is_leaf:
        return node.value
    return apply_op(node.op, evaluate(node.left, p), evaluate(node.right, p), p)


# ---------------------------------------------------------------- serialization

@dataclass
class Example:
    tokens: list            # CLS first
    answer: int
    depth: int
    n_ops: int
    root_pos: int           # value position of the root
    nodes: list             # (op_pos, value, height, level, left_pos, right_pos) per operator
    template: str = ""      # hash of the token sequence with operands masked
    group: int = -1         # index of the template within its batch or split
    meta: dict = field(default_factory=dict)


def serialize(root: Node, fmt: str = "infix"):
    toks = [CLS]
    nodes = []

    def rec(node, level):
        if node.is_leaf:
            pos = len(toks)
            toks.append(DIGIT0 + node.value)
            return pos
        if fmt == "infix":
            toks.append(LP)
            lpos = rec(node.left, level + 1)
            opos = len(toks)
            toks.append(node.op)
            rpos = rec(node.right, level + 1)
            toks.append(RP)
        elif fmt == "postfix":
            lpos = rec(node.left, level + 1)
            rpos = rec(node.right, level + 1)
            opos = len(toks)
            toks.append(node.op)
        else:
            raise ValueError(fmt)
        nodes.append((opos, node.value, node_height(node), level, lpos, rpos))
        return opos

    root_pos = rec(root, 0)
    return toks, nodes, root_pos


def node_height(node: Node) -> int:
    return node.depth()


def template_key(tokens) -> str:
    masked = bytes(MASK if is_digit(t) else t for t in tokens)
    return hashlib.sha1(masked).hexdigest()[:16]


def make_example(root: Node, p: int, fmt: str) -> Example:
    toks, nodes, root_pos = serialize(root, fmt)
    return Example(tokens=toks, answer=root.value, depth=root.depth(), n_ops=root.n_ops(),
                   root_pos=root_pos, nodes=nodes, template=template_key(toks))


# ---------------------------------------------------------------- token-level checks

def depth_from_tokens(tokens, fmt: str = "infix") -> int:
    """Depth read off the token sequence alone, as the models' step count uses it."""
    if fmt == "infix":
        cur = best = 0
        for t in tokens:
            if t == LP:
                cur += 1
                best = max(best, cur)
            elif t == RP:
                cur -= 1
        return best
    stack = []
    for t in tokens:
        if is_digit(t) or t == MASK:
            stack.append(0)
        elif t in OP_TOKENS:
            b, a = stack.pop(), stack.pop()
            stack.append(1 + max(a, b))
    return stack[-1] if stack else 0


def eval_tokens(tokens, p: int, fmt: str = "infix") -> int:
    """Evaluate a token sequence without the tree (an independent check)."""
    toks = [t for t in tokens if t not in (CLS, PAD)]
    if fmt == "postfix":
        stack = []
        for t in toks:
            if is_digit(t):
                stack.append(t - DIGIT0)
            else:
                b, a = stack.pop(), stack.pop()
                stack.append(apply_op(t, a, b, p))
        return stack[0]
    vals, ops = [], []
    for t in toks:
        if is_digit(t):
            vals.append(t - DIGIT0)
        elif t in OP_TOKENS:
            ops.append(t)
        elif t == RP:
            b, a = vals.pop(), vals.pop()
            vals.append(apply_op(ops.pop(), a, b, p))
    return vals[0]


# ---------------------------------------------------------------- splits

@dataclass
class SplitSpec:
    name: str
    depths: tuple
    n_min: int = 1
    n_max: int = 10
    operands: str = "noabs"         # "noabs" or "uniform"
    shape: str = "random"           # random, left_chain, right_chain, complete, november
    templates_per_depth: int = 500
    sets_per_template: int = 4


def default_splits(scale: float = 1.0):
    """The November splits. scale shrinks the number of templates (for pilots)."""
    t = lambda n: max(1, int(round(n * scale)))
    return [
        SplitSpec("val", (1, 2, 3, 4, 5), 1, 12, "noabs", templates_per_depth=t(200)),
        SplitSpec("A_in_range", (1, 2, 3, 4), 1, 10, "noabs", templates_per_depth=t(500)),
        SplitSpec("B_longer", (4,), 11, 15, "noabs", templates_per_depth=t(500)),
        SplitSpec("C_deeper", (5, 6, 7, 8), 5, 10, "noabs", templates_per_depth=t(500)),
        SplitSpec("D_deeper_longer", (5, 6, 7, 8), 5, 24, "noabs", templates_per_depth=t(500)),
        SplitSpec("D_uniform", (5, 6, 7, 8), 5, 24, "uniform", templates_per_depth=t(500)),
        SplitSpec("E_far", (12, 16), 12, 48, "noabs", templates_per_depth=t(250)),
        SplitSpec("shape_left_chain", (5, 6, 7, 8), operands="noabs", shape="left_chain", templates_per_depth=t(250)),
        SplitSpec("shape_right_chain", (5, 6, 7, 8), operands="noabs", shape="right_chain", templates_per_depth=t(250)),
        SplitSpec("shape_complete", (5, 6), operands="noabs", shape="complete", templates_per_depth=t(250)),
    ]


def _shape_for(rng, spec: SplitSpec, d: int) -> Node:
    if spec.shape == "random":
        lo, hi = n_range(d, spec.n_min, spec.n_max)
        return sample_random_shape(rng, d, rng.randint(lo, hi))
    if spec.shape == "november":
        return sample_november_shape(rng, d)
    return sample_named_shape(rng, d, spec.shape)


def build_split(spec: SplitSpec, p: int, fmt: str, seed: int, exclude=frozenset(), unique: bool = True):
    """Examples grouped by template: sets_per_template consecutive examples share one."""
    rng = random.Random(f"{spec.name}|{seed}|{p}|{fmt}")
    out, seen, group = [], set(), 0
    for d in spec.depths:
        if spec.shape == "random" and n_range(d, spec.n_min, spec.n_max) is None:
            raise ValueError(f"{spec.name}: no tree of depth {d} with {spec.n_min}..{spec.n_max} operators")
        made, tries = 0, 0
        while made < spec.templates_per_depth:
            tries += 1
            shape = _shape_for(rng, spec, d)
            probe = shape.copy_shape()
            assign_uniform(rng, probe, p)
            key = template_key(serialize(probe, fmt)[0])
            if key in exclude:
                continue
            if unique and key in seen and tries < 50 * spec.templates_per_depth:
                continue
            seen.add(key)
            for _ in range(spec.sets_per_template):
                tree = shape.copy_shape()
                if spec.operands == "noabs":
                    assign_noabs(rng, tree, p)
                else:
                    assign_uniform(rng, tree, p)
                ex = make_example(tree, p, fmt)
                ex.group = group
                ex.meta["split"] = spec.name
                out.append(ex)
            group += 1
            made += 1
    return out


class TrainSampler:
    """Training batches on the fly: G templates x K operand sets, uniform operands.

    Depth d is uniform over the allowed depths, then N is uniform over the feasible
    range within [d, n_max]. Templates in `exclude` are never drawn.
    """

    def __init__(self, p=7, fmt="infix", depths=(1, 2, 3, 4), n_max=10, operands="uniform",
                 exclude=frozenset(), seed=0):
        self.p, self.fmt, self.depths, self.n_max = p, fmt, tuple(depths), n_max
        self.operands, self.exclude = operands, exclude
        self.rng = random.Random(seed)

    def batch(self, G: int, K: int, max_depth: int | None = None):
        depths = [d for d in self.depths if max_depth is None or d <= max_depth]
        out = []
        for g in range(G):
            while True:
                d = self.rng.choice(depths)
                lo, hi = n_range(d, 1, self.n_max)
                shape = sample_random_shape(self.rng, d, self.rng.randint(lo, hi))
                probe = shape.copy_shape()
                assign_uniform(self.rng, probe, self.p)
                if template_key(serialize(probe, self.fmt)[0]) not in self.exclude:
                    break
            for _ in range(K):
                tree = shape.copy_shape()
                if self.operands == "noabs":
                    assign_noabs(self.rng, tree, self.p)
                else:
                    assign_uniform(self.rng, tree, self.p)
                ex = make_example(tree, self.p, self.fmt)
                ex.group = g
                out.append(ex)
        return out


def heldout_templates(splits, min_depth: int = 3):
    """Templates of in-range evaluation sets that training must not draw.
    Depths 1 and 2 have too few templates (3 and 45) to hold any out."""
    return frozenset(ex.template for ex in splits if ex.depth >= min_depth)


# ---------------------------------------------------------------- batching

def collate(examples, p: int, anchor_mode: str = "fresh", gen: torch.Generator | None = None,
            fmt: str = "infix"):
    """Pad a list of examples into tensors.

    tok_exec    true tokens (executor, LOOP, STD, and the VIS compiler)
    tok_blind   operands replaced by MASK (BLIND compiler)
    tok_anchor  operands replaced by random digits (ANCHOR compiler); "fresh" draws new
                digits per example, "shared" draws one set per template group
    ptr_left, ptr_right  true child value positions at operator tokens; CLS points to the
                root; every other position points to itself (ORACLE program)
    aux_target  value of each subexpression at its operator token, -100 elsewhere
    """
    B = len(examples)
    L = max(len(ex.tokens) for ex in examples)
    tok = torch.full((B, L), PAD, dtype=torch.long)
    for b, ex in enumerate(examples):
        tok[b, : len(ex.tokens)] = torch.tensor(ex.tokens)
    pad_mask = tok != PAD
    digit = tok >= DIGIT0
    tok_blind = torch.where(digit, torch.full_like(tok, MASK), tok)

    groups = torch.tensor([ex.group for ex in examples])
    if anchor_mode == "fresh":
        rnd = torch.randint(0, p, (B, L), generator=gen)
    elif anchor_mode == "shared":
        uniq, inv = torch.unique(groups, return_inverse=True)
        rnd = torch.randint(0, p, (len(uniq), L), generator=gen)[inv]
    else:
        raise ValueError(anchor_mode)
    tok_anchor = torch.where(digit, DIGIT0 + rnd, tok)

    ar = torch.arange(L).expand(B, L).clone()
    ptr_left, ptr_right = ar.clone(), ar.clone()
    aux = torch.full((B, L), -100, dtype=torch.long)
    height = torch.full((B, L), -1, dtype=torch.long)
    level = torch.full((B, L), -1, dtype=torch.long)
    for b, ex in enumerate(examples):
        for (opos, val, h, lev, lpos, rpos) in ex.nodes:
            ptr_left[b, opos], ptr_right[b, opos] = lpos, rpos
            aux[b, opos], height[b, opos], level[b, opos] = val, h, lev
        ptr_left[b, 0] = ptr_right[b, 0] = ex.root_pos
    depth_tok = torch.tensor([depth_from_tokens(ex.tokens, fmt) for ex in examples])
    return {
        "tok_exec": tok, "tok_blind": tok_blind, "tok_anchor": tok_anchor, "pad_mask": pad_mask,
        "ptr_left": ptr_left, "ptr_right": ptr_right, "aux_target": aux,
        "node_height": height, "node_level": level,
        "answer": torch.tensor([ex.answer for ex in examples]),
        "depth": depth_tok, "n_ops": torch.tensor([ex.n_ops for ex in examples]),
        "group": groups,
    }


# ---------------------------------------------------------------- dataset statistics

def ignorable_operands(root: Node, p: int) -> list:
    """For each leaf (left to right): True if no value of that leaf can change the answer
    with the other leaves held fixed. Follows the image of Z_p up the path to the root."""
    out = []

    def rec(node, path):
        if node.is_leaf:
            image = set(range(p))
            for parent, side in reversed(path):
                sib = parent.right if side == 0 else parent.left
                sv = evaluate(sib, p)
                image = {apply_op(parent.op, x, sv, p) if side == 0 else apply_op(parent.op, sv, x, p)
                         for x in image}
                if len(image) == 1:
                    break
            out.append(len(image) == 1)
            return
        rec(node.left, path + [(node, 0)])
        rec(node.right, path + [(node, 1)])

    rec(root, [])
    return out
