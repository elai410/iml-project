import itertools
import random

import pytest
import torch

from lp import data as D

P = 7


def test_random_shape_has_exact_depth_and_size():
    rng = random.Random(0)
    for d in range(1, 9):
        lo, hi = d, min((1 << d) - 1, 24)
        for n in range(lo, hi + 1):
            t = D.sample_random_shape(rng, d, n)
            assert t.depth() == d and t.n_ops() == n


def test_named_shapes():
    rng = random.Random(1)
    for d in range(1, 7):
        assert D.sample_named_shape(rng, d, "left_chain").n_ops() == d
        assert D.sample_named_shape(rng, d, "right_chain").depth() == d
        c = D.sample_named_shape(rng, d, "complete")
        assert c.n_ops() == (1 << d) - 1 and c.depth() == d


def _all_values_change_root(tree, p):
    base = D.evaluate(tree, p)
    for leaf in tree.leaves():
        old = leaf.value
        for v in range(p):
            if v == old:
                continue
            leaf.value = v
            if D.evaluate(tree, p) == base:
                leaf.value = old
                return False
        leaf.value = old
    return True


def test_noabs_every_operand_changes_the_answer():
    rng = random.Random(2)
    for d in range(1, 9):
        for _ in range(40):
            t = D.sample_random_shape(rng, d, rng.randint(d, min((1 << d) - 1, 24)))
            D.assign_noabs(rng, t, P)
            # values assigned top-down must agree with bottom-up evaluation
            assert D.evaluate(t, P) == t.value
            assert _all_values_change_root(t, P)
            assert not any(D.ignorable_operands(t, P))


def test_noabs_has_no_zero_under_multiplication():
    rng = random.Random(3)
    for _ in range(300):
        t = D.sample_random_shape(rng, 6, rng.randint(6, 24))
        D.assign_noabs(rng, t, P)
        stack = [t]
        while stack:
            n = stack.pop()
            if not n.is_leaf:
                if n.op == D.MUL:
                    assert n.left.value != 0 and n.right.value != 0
                stack += [n.left, n.right]


def test_ignorable_matches_brute_force_mod10():
    rng = random.Random(4)
    for _ in range(200):
        t = D.sample_november_shape(rng, 5)
        D.assign_uniform(rng, t, 10)
        fast = D.ignorable_operands(t, 10)
        base = D.evaluate(t, 10)
        brute = []
        for leaf in t.leaves():
            old = leaf.value
            changes = False
            for v in range(10):
                leaf.value = v
                if D.evaluate(t, 10) != base:
                    changes = True
            leaf.value = old
            brute.append(not changes)
        assert fast == brute


@pytest.mark.parametrize("fmt", ["infix", "postfix"])
def test_serialization_evaluates_and_reports_depth(fmt):
    rng = random.Random(5)
    for _ in range(300):
        d = rng.randint(1, 8)
        t = D.sample_random_shape(rng, d, rng.randint(d, min((1 << d) - 1, 30)))
        D.assign_uniform(rng, t, P)
        ex = D.make_example(t, P, fmt)
        assert D.eval_tokens(ex.tokens, P, fmt) == ex.answer == D.evaluate(t, P)
        assert D.depth_from_tokens(ex.tokens, fmt) == d
        n = t.n_ops()
        assert len(ex.tokens) == 1 + (4 * n + 1 if fmt == "infix" else 2 * n + 1)


@pytest.mark.parametrize("fmt", ["infix", "postfix"])
def test_oracle_pointers_execute_to_the_answer(fmt):
    """Synchronous execution along the true pointers gives every node's value after
    depth steps, and CLS reads the answer one step later."""
    rng = random.Random(6)
    for _ in range(100):
        d = rng.randint(1, 8)
        t = D.sample_random_shape(rng, d, rng.randint(d, min((1 << d) - 1, 24)))
        D.assign_uniform(rng, t, P)
        ex = D.make_example(t, P, fmt)
        b = D.collate([ex], P, fmt=fmt)
        toks, pl, pr = b["tok_exec"][0].tolist(), b["ptr_left"][0].tolist(), b["ptr_right"][0].tolist()
        vals = [tk - D.DIGIT0 if D.is_digit(tk) else 0 for tk in toks]
        for _ in range(d + 1):
            new = list(vals)
            for i, tk in enumerate(toks):
                if tk in D.OP_TOKENS:
                    new[i] = D.apply_op(tk, vals[pl[i]], vals[pr[i]], P)
                elif tk == D.CLS:
                    new[i] = vals[pl[i]]
            vals = new
        assert vals[0] == ex.answer
        for (opos, val, h, lev, lp_, rp_) in ex.nodes:
            assert vals[opos] == val


def test_split_groups_share_templates_and_differ_in_operands():
    spec = D.SplitSpec("t", (3, 4), 1, 10, "noabs", templates_per_depth=20, sets_per_template=4)
    exs = D.build_split(spec, P, "infix", seed=0)
    assert len(exs) == 2 * 20 * 4
    for g in range(40):
        grp = exs[4 * g: 4 * g + 4]
        assert len({e.group for e in grp}) == 1
        assert len({e.template for e in grp}) == 1
    # templates are unique across groups at these depths
    assert len({e.template for e in exs}) == 40
    # the same seed gives the same split
    assert [e.tokens for e in D.build_split(spec, P, "infix", seed=0)] == [e.tokens for e in exs]


def test_training_never_draws_held_out_templates():
    spec = D.SplitSpec("hold", (3, 4), 1, 10, "noabs", templates_per_depth=150, sets_per_template=1)
    held = D.heldout_templates(D.build_split(spec, P, "infix", seed=0))
    s = D.TrainSampler(P, "infix", (3, 4), 10, exclude=held, seed=0)
    for _ in range(100):
        for ex in s.batch(8, 2):
            assert ex.template not in held


def test_collate_views():
    rng = random.Random(7)
    exs = []
    for g in range(3):
        t = D.sample_random_shape(rng, 3, 5)
        for _ in range(4):
            tr = t.copy_shape()
            D.assign_uniform(rng, tr, P)
            ex = D.make_example(tr, P, "infix")
            ex.group = g
            exs.append(ex)
    gen = torch.Generator().manual_seed(0)
    b = D.collate(exs, P, "shared", gen)
    digit = b["tok_exec"] >= D.DIGIT0
    assert not (b["tok_blind"] >= D.DIGIT0).any()
    assert ((b["tok_blind"] == D.MASK) == digit).all()
    assert ((b["tok_anchor"] >= D.DIGIT0) == digit).all()
    assert (b["tok_anchor"][~digit] == b["tok_exec"][~digit]).all()
    for g in range(3):
        rows = b["tok_anchor"][4 * g: 4 * g + 4]
        assert (rows == rows[0]).all()
    bf = D.collate(exs, P, "fresh", gen)
    assert not all((bf["tok_anchor"][4 * g: 4 * g + 4] == bf["tok_anchor"][4 * g]).all() for g in range(3))
