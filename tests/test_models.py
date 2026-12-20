import random

import pytest
import torch

from lp import data as D
from lp.models import build_model, geometric_weights, TwoStage, StructBias, Structure, nesting_level, token_types

P = 7
CONFIGS = [
    ("std", "softmax", "static", "none"),
    ("loop", "softmax", "static", "none"),
    ("loop", "geometric", "static", "none"),
    ("vis", "softmax", "static", "none"),
    ("vis", "softmax", "per_step", "compiler"),
    ("anchor", "softmax", "static", "none"),
    ("anchor", "geometric", "static", "none"),
    ("blind", "softmax", "per_step", "none"),
    ("blind", "geometric", "static", "compiler"),
    ("oracle", "softmax", "static", "none"),
    ("anchor", "softmax", "static", "none", "rel", "given"),
    ("vis", "softmax", "static", "none", "rel", "learned"),
    ("blind", "softmax", "per_step", "compiler", "rel", "given"),
    ("anchor", "geometric", "static", "none", "rel", "learned"),
    ("anchor", "softmax", "static", "none", "abs", "given"),
    ("loop", "softmax", "static", "none", "rel", "given"),
    ("loop", "softmax", "static", "none", "abs", "learned"),
]


def make(arm, family, program, codes, struct="none", coord="given", seed=0):
    torch.manual_seed(seed)
    return build_model(arm, P, 32, 4, family, program, codes, std_layers=3, struct=struct, coord=coord).eval()


def examples(depths, seed=0):
    rng = random.Random(seed)
    out = []
    for g, d in enumerate(depths):
        t = D.sample_random_shape(rng, d, d + 1 if d > 1 else 1)
        D.assign_uniform(rng, t, P)
        ex = D.make_example(t, P, "infix")
        ex.group = g
        out.append(ex)
    return out


def test_geometric_weights_match_definition():
    torch.manual_seed(0)
    L = 7
    P_ = torch.rand(2, 3, L, L) * (1 - torch.eye(L))
    A = geometric_weights(P_)
    for b in range(2):
        for h in range(3):
            for i in range(L):
                for j in range(L):
                    if i == j:
                        assert A[b, h, i, j] == 0
                        continue
                    closer = [k for k in range(L) if k != i and (abs(k - i) < abs(j - i) or (abs(k - i) == abs(j - i) and k < j))]
                    want = P_[b, h, i, j] * torch.prod(torch.stack([1 - P_[b, h, i, k] for k in closer])) if closer else P_[b, h, i, j]
                    assert torch.allclose(A[b, h, i, j], want, atol=1e-5)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_padding_and_extra_steps_do_not_change_an_example(cfg):
    """An example's output is the same alone and in a batch with a longer, deeper example
    (padding masked, extra steps of the batch frozen for it)."""
    m = make(*cfg)
    short, long_ = examples([2, 5], seed=1)
    gen = torch.Generator().manual_seed(0)
    both = D.collate([short, long_], P, "fresh", gen)
    alone = D.collate([short], P, "fresh", gen)
    alone["tok_anchor"] = both["tok_anchor"][:1, : alone["tok_exec"].shape[1]]
    with torch.no_grad():
        o_both = m(both, both["depth"] + 2)
        o_alone = m(alone, alone["depth"] + 2)
    assert torch.allclose(o_both["ans"][0], o_alone["ans"][0], atol=1e-4)
    L = alone["tok_exec"].shape[1]
    assert torch.allclose(o_both["aux"][0, :L], o_alone["aux"][0], atol=1e-4)


@pytest.mark.parametrize("family,struct,coord", [("softmax", "none", "given"), ("geometric", "none", "given"),
                                                  ("softmax", "rel", "given"), ("softmax", "rel", "learned")])
def test_blind_and_anchor_programs_do_not_see_executed_operands(family, struct, coord):
    for arm in ("blind", "anchor"):
        m = make(arm, family, "static", "none", struct, coord)
        ex = examples([4], seed=2)[0]
        gen = torch.Generator().manual_seed(0)
        b1 = D.collate([ex], P, "fresh", gen)
        b2 = {k: v.clone() for k, v in b1.items()}
        digit = b2["tok_exec"] >= D.DIGIT0
        b2["tok_exec"] = torch.where(digit, D.DIGIT0 + (b2["tok_exec"] - D.DIGIT0 + 1) % P, b2["tok_exec"])
        with torch.no_grad():
            A1 = m.compile(b1, b1["depth"] + 2)[2]
            A2 = m.compile(b2, b2["depth"] + 2)[2]
        assert torch.equal(A1, A2)


def test_vis_program_does_see_executed_operands():
    m = make("vis", "softmax", "static", "none")
    ex = examples([4], seed=3)[0]
    b1 = D.collate([ex], P)
    b2 = {k: v.clone() for k, v in b1.items()}
    digit = b2["tok_exec"] >= D.DIGIT0
    b2["tok_exec"] = torch.where(digit, D.DIGIT0 + (b2["tok_exec"] - D.DIGIT0 + 1) % P, b2["tok_exec"])
    with torch.no_grad():
        A1 = m.compile(b1, b1["depth"] + 2)[2]
        A2 = m.compile(b2, b2["depth"] + 2)[2]
    assert not torch.allclose(A1, A2)


@pytest.mark.parametrize("cfg", CONFIGS)
def test_gradients_reach_every_trainable_part(cfg):
    m = make(*cfg).train()
    exs = examples([1, 2, 3, 4], seed=4)
    b = D.collate(exs, P)
    out = m(b, b["depth"] + 2)
    loss = torch.nn.functional.cross_entropy(out["ans"], b["answer"]) + \
        torch.nn.functional.cross_entropy(out["aux"].reshape(-1, P), b["aux_target"].reshape(-1), ignore_index=-100)
    loss.backward()
    if isinstance(m, TwoStage) and m.arm != "oracle":
        g = sum(p.grad.abs().sum() for p in m.compiler.parameters() if p.grad is not None)
        assert g > 0
    g = sum(p.grad.abs().sum() for p in m.parameters() if p.grad is not None)
    assert g > 0


def test_oracle_maps_are_the_true_pointers():
    m = make("oracle", "softmax", "static", "none")
    ex = examples([3], seed=5)[0]
    b = D.collate([ex], P)
    A = m.oracle_maps(b)
    assert torch.equal(A[0, 0].argmax(-1), b["ptr_left"][0])
    assert torch.equal(A[0, 1].argmax(-1), b["ptr_right"][0])


def test_nesting_level_and_types():
    ex = examples([2], seed=6)[0]
    toks = torch.tensor([ex.tokens])
    c = nesting_level(toks)[0].tolist()
    types = token_types(toks)[0].tolist()
    # brackets and the operator of a node share its level; its children sit one deeper
    for (opos, val, h, lev, lpos, rpos) in ex.nodes:
        assert c[opos] == lev + 1
        for child in (lpos, rpos):
            if types[child] == 4:
                assert c[child] == c[opos] + 1
            else:
                assert c[child] == c[opos]
    assert c[0] == 0 and types[0] == 1


def test_struct_bias_is_invariant_to_depth_shifts():
    torch.manual_seed(0)
    sb = StructBias(3, K=3)
    torch.nn.init.normal_(sb.table)
    toks = torch.tensor([examples([3], seed=7)[0].tokens])
    c, types = nesting_level(toks), token_types(toks)
    assert torch.allclose(sb(c, types), sb(c + 5.0, types))
    # integer levels read table entries exactly
    b = sb(c, types)
    i, j = 3, 5
    d = int((c[0, j] - c[0, i]).clamp(-3, 3)) + 3
    direction = 0 if j < i else (1 if j == i else 2)
    assert torch.allclose(b[0, :, i, j], sb.table[:, direction, d, types[0, j]])


def test_structure_never_depends_on_operand_values():
    ex = examples([4], seed=8)[0]
    b = D.collate([ex], P)
    for coord in ("given", "learned"):
        st = Structure("rel", coord)
        t1, c1 = st(b["tok_exec"])
        t2, c2 = st(b["tok_blind"])
        t3, c3 = st(b["tok_anchor"])
        assert torch.equal(t1, t2) and torch.equal(t1, t3)
        assert torch.allclose(c1, c2) and torch.allclose(c1, c3)


def test_randomized_positions_run_and_keep_padding_masked():
    m = make("anchor", "softmax", "static", "none", "rel", "learned").train()
    exs = examples([1, 2, 3], seed=9)
    b = D.collate(exs, P)
    B_, L_ = b["tok_exec"].shape
    b["pos"] = torch.rand(B_, 128).topk(L_, dim=-1).indices.sort(-1).values
    out = m(b, b["depth"] + 2)
    assert out["ans"].shape == (B_, P) and torch.isfinite(out["ans"]).all()
