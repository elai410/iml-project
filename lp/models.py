"""Models: STD, LOOP, the two-stage compiler/executor arms, and ORACLE.

Two attention families, chosen with `family`:
  softmax    scaled dot-product attention with a T5-style relative position bias and a
             learned linear distance penalty per head.
  geometric  nearest-match attention after the Neural Data Router (Csordas et al., 2022):
             each key j gets a match probability p_ij, and the weight on j is p_ij times
             the probability that no closer key matched. Ties at equal distance go left
             first. The block adds a copy gate whose bias starts at -3.

Structure in attention, chosen with `struct` (compiler and LOOP only):
  none  attention sees token content and token offsets only.
  abs   absolute nesting state: a learned embedding of each token's nesting level is added
        to its input, as a recurrent state is fed into attention in STT. Unseen depths give
        unseen inputs.
  rel   depth-relative attention: every attention score gets a learned bias indexed by the
        difference in nesting level between query and key (clamped to [-K, K]), by the
        direction (left, self, right), and by the key's token type. Adding a constant to
        every nesting level leaves every score unchanged, so routing is invariant to depth
        shifts by construction.
The nesting level comes from `coord`: "given" counts brackets (for postfix: stack height);
"learned" is a learned counter, the running sum of a learned increment per token type.
Token types and the counter never depend on operand values.

Two-stage arms (VIS, ANCHOR, BLIND) share one architecture and differ only in what the
compiler reads at operand positions: the true digits (VIS), random digits that have
nothing to do with the executed ones (ANCHOR), or a MASK token (BLIND).

The compiler emits a program: Hp attention maps over the positions. With
program="static" it emits one set of maps after its last step and the executor reuses
them at every step. With program="per_step" it emits a new set at each step (the
November design). The executor has no attention of its own: values move between
positions only along the program's maps.

exec_codes="none" gives the executor nothing from the compiler but the maps; the
executor reads the true tokens itself. exec_codes="compiler" also feeds the compiler's
state vectors into the executor's MLP (the November design). In VIS that second channel
can carry operand values, so the compiler could compute answers itself.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import ADD, CLS, DIGIT0, LP, MASK, MUL, PAD, RP, SUB

N_TYPES = 6  # pad, cls, (, ), operator, operand


def token_types(tokens: torch.Tensor) -> torch.Tensor:
    """Value-free token type: 0 pad, 1 CLS, 2 '(', 3 ')', 4 operator, 5 operand or MASK."""
    t = torch.zeros_like(tokens)
    t = torch.where(tokens == CLS, torch.ones_like(t), t)
    t = torch.where(tokens == LP, torch.full_like(t, 2), t)
    t = torch.where(tokens == RP, torch.full_like(t, 3), t)
    is_op = (tokens == ADD) | (tokens == SUB) | (tokens == MUL)
    t = torch.where(is_op, torch.full_like(t, 4), t)
    is_val = (tokens >= DIGIT0) | (tokens == MASK)
    return torch.where(is_val, torch.full_like(t, 5), t)


def nesting_level(tokens: torch.Tensor, fmt: str = "infix") -> torch.Tensor:
    """Given coordinate. Infix: number of '(' at or before i minus number of ')' before i,
    so a bracket pair and its operator share a level and children sit one level deeper.
    Postfix: stack height after the token (operands +1, operators -1)."""
    if fmt == "infix":
        lp = (tokens == LP).long()
        rp = (tokens == RP).long()
        return (lp.cumsum(-1) - (rp.cumsum(-1) - rp)).float()
    types = token_types(tokens)
    inc = (types == 5).long() - (types == 4).long()
    return inc.cumsum(-1).float()


# ---------------------------------------------------------------- positions

def t5_bucket(rel: torch.Tensor, num_buckets: int = 32, max_distance: int = 64) -> torch.Tensor:
    """Bidirectional T5 bucket of the offset rel = j - i."""
    nb = num_buckets // 2
    ret = (rel > 0).long() * nb
    n = rel.abs()
    max_exact = nb // 2
    large = max_exact + (torch.log(n.float().clamp(min=1) / max_exact)
                         / math.log(max_distance / max_exact) * (nb - max_exact)).long()
    large = large.clamp(max=nb - 1)
    return ret + torch.where(n < max_exact, n, large)


class RelPos(nn.Module):
    """Relative position bias. pos [B, L] (optional) gives each token's position; training
    can pass randomized increasing positions (Ruoss et al., 2023)."""

    def __init__(self, H: int, num_buckets: int = 32, max_distance: int = 64, slope: bool = True):
        super().__init__()
        self.num_buckets, self.max_distance = num_buckets, max_distance
        self.bias = nn.Embedding(num_buckets, H)
        nn.init.zeros_(self.bias.weight)
        self.slope_raw = nn.Parameter(torch.full((H,), -3.0)) if slope else None

    def forward(self, L: int, device, pos: torch.Tensor | None = None) -> torch.Tensor:
        if pos is None:
            p = torch.arange(L, device=device)
            rel = (p[None, :] - p[:, None])[None]             # [1, L, L], [i, j] = j - i
        else:
            rel = pos[:, None, :] - pos[:, :, None]           # [B, L, L]
        b = self.bias(t5_bucket(rel, self.num_buckets, self.max_distance)).permute(0, 3, 1, 2)
        if self.slope_raw is not None:
            b = b - F.softplus(self.slope_raw)[None, :, None, None] * rel.abs().float()[:, None]
        return b  # [1 or B, H, L, L]


class StructBias(nn.Module):
    """Depth-relative bias: table[h, direction, clamp(c_j - c_i, -K, K), type_j], with
    linear interpolation between integer differences (for a learned, real-valued counter)."""

    def __init__(self, H: int, K: int = 3):
        super().__init__()
        self.H, self.K = H, K
        self.nb = 2 * K + 2  # one spare slot so interpolation at +K stays in range
        self.table = nn.Parameter(torch.zeros(H, 3, self.nb, N_TYPES))

    def forward(self, c: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        B, L = c.shape
        K = self.K
        d = (c[:, None, :] - c[:, :, None]).clamp(-K, K) + K          # [B, i, j] in [0, 2K]
        lo = d.floor().long().clamp(0, 2 * K)
        frac = (d - lo.float()).clamp(0, 1)
        ar = torch.arange(L, device=c.device)
        direction = torch.where(ar[None, :] < ar[:, None], 0, torch.where(ar[None, :] == ar[:, None], 1, 2))
        kt = types[:, None, :].expand(B, L, L)
        base = direction[None] * self.nb
        idx_lo = (base + lo) * N_TYPES + kt
        idx_hi = (base + lo + 1) * N_TYPES + kt
        flat = self.table.view(self.H, -1)
        b_lo = flat[:, idx_lo]                                           # [H, B, L, L]
        b_hi = flat[:, idx_hi]
        out = (1 - frac)[None] * b_lo + frac[None] * b_hi
        return out.permute(1, 0, 2, 3)                                   # [B, H, L, L]


# ---------------------------------------------------------------- attention

def geometric_weights(P: torch.Tensor) -> torch.Tensor:
    """A[..., i, j] = P[i, j] * prod over keys k closer to i than j of (1 - P[i, k]).

    Order of keys for query i: offsets -1, +1, -2, +2, ... (left first on ties).
    P must already be zero on the diagonal and on padded keys.
    """
    L = P.shape[-1]
    device = P.device
    m = torch.arange(2 * (L - 1), device=device)
    r = torch.where(m % 2 == 0, -(m // 2 + 1), m // 2 + 1)          # [M]
    idx = torch.arange(L, device=device)[:, None] + r[None, :]       # [L, M]
    valid = (idx >= 0) & (idx < L)
    idx_c = idx.clamp(0, L - 1)
    shape = P.shape[:-2] + (L, 2 * (L - 1))
    Prel = torch.gather(P, -1, idx_c.expand(shape)) * valid
    logq = torch.log1p(-Prel.clamp(max=1 - 1e-6))
    excl = torch.cumsum(logq, dim=-1) - logq
    Arel = Prel * torch.exp(excl) * valid
    A = torch.zeros_like(P)
    return A.scatter_add(-1, idx_c.expand(shape), Arel)


class SoftmaxAttention(nn.Module):
    def __init__(self, D: int, H: int):
        super().__init__()
        self.H, self.dh = H, D // H
        self.qkv = nn.Linear(D, 3 * D)
        self.o = nn.Linear(D, D)
        self.rel = RelPos(H)

    def position_bias(self, L, device, pos=None):
        return self.rel(L, device, pos)

    def forward(self, x, key_mask, return_attn=False, bias=None):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        if bias is None:
            bias = self.position_bias(L, x.device)
        logits = q @ k.transpose(-1, -2) / math.sqrt(self.dh) + bias
        logits = logits.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        A = logits.softmax(-1)
        out = (A @ v).transpose(1, 2).reshape(B, L, D)
        return self.o(out), (A if return_attn else None)


class GeometricAttention(nn.Module):
    def __init__(self, D: int, H: int):
        super().__init__()
        self.H, self.dh = H, D // H
        self.qkv = nn.Linear(D, 3 * D)
        self.o = nn.Linear(D, D)
        self.dir = nn.Linear(D, 2 * H)  # query-dependent bias for keys on the left and right

    def position_bias(self, L, device, pos=None):
        return None  # geometric attention uses order, not distances

    def probs(self, q, k, x, key_mask, bias=None):
        B, H, L, _ = q.shape
        z = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        d = self.dir(x).view(B, L, 2, H).permute(0, 3, 1, 2)          # [B, H, L, 2]
        pos = torch.arange(L, device=x.device)
        left = (pos[None, :] < pos[:, None])                          # [i, j]: j left of i
        z = z + torch.where(left[None, None], d[..., 0:1], d[..., 1:2])
        if bias is not None:
            z = z + bias
        P = torch.sigmoid(z)
        eye = torch.eye(L, device=x.device, dtype=torch.bool)
        return P * key_mask[:, None, None, :] * (~eye)

    def forward(self, x, key_mask, return_attn=False, bias=None):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        A = geometric_weights(self.probs(q, k, x, key_mask, bias))
        out = (A @ v).transpose(1, 2).reshape(B, L, D)
        return self.o(out), (A if return_attn else None)


def mlp(din: int, dhid: int, dout: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(din, dhid), nn.GELU(), nn.Linear(dhid, dout))


class Block(nn.Module):
    """Pre-norm block. The geometric family adds the NDR copy gate."""

    def __init__(self, D: int, H: int, family: str = "softmax", ff: int = 4):
        super().__init__()
        self.family = family
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = SoftmaxAttention(D, H) if family == "softmax" else GeometricAttention(D, H)
        self.ff = mlp(D, ff * D, D)
        if family == "geometric":
            self.gate = nn.Linear(D, D)
            nn.init.constant_(self.gate.bias, -3.0)

    def forward(self, x, key_mask, return_attn=False, bias=None):
        a, A = self.attn(self.ln1(x), key_mask, return_attn, bias)
        if self.family == "geometric":
            h = self.ln2(x + a)
            g = torch.sigmoid(self.gate(h))
            return g * self.ff(h) + (1 - g) * x, A
        h = x + a
        return h + self.ff(self.ln2(h)), A


def add_bias(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return a + b


# ---------------------------------------------------------------- structure

class Structure(nn.Module):
    """Token types and the nesting coordinate, from the tokens alone (never from values).
    A learned coordinate is the running sum of a learned increment per token type."""

    def __init__(self, struct: str = "none", coord: str = "given", fmt: str = "infix"):
        super().__init__()
        self.struct, self.coord, self.fmt = struct, coord, fmt
        if struct != "none" and coord == "learned":
            self.inc = nn.Parameter(0.5 * torch.randn(N_TYPES))

    def forward(self, tokens):
        types = token_types(tokens)
        if self.struct == "none":
            return types, None
        if self.coord == "given":
            c = nesting_level(tokens, self.fmt)
        else:
            c = self.inc[types].masked_fill(types == 0, 0.0).cumsum(-1)
        return types, c


# ---------------------------------------------------------------- looped encoder

class LoopedEncoder(nn.Module):
    """One shared block applied for a per-example number of steps.

    The token embedding is added again at every step and the state is normalized first
    (Bansal et al., 2022). An example stops changing once its own step count is reached.
    The attention bias (positions, and structure when struct != none) is computed once.
    """

    def __init__(self, vocab: int, D: int, H: int, family: str, struct: str = "none",
                 coord: str = "given", fmt: str = "infix", K: int = 3):
        super().__init__()
        self.emb = nn.Embedding(vocab, D)
        self.block = Block(D, H, family)
        self.ln_state = nn.LayerNorm(D)
        self.struct = struct
        self.structure = Structure(struct, coord, fmt)
        if struct == "rel":
            self.sbias = StructBias(H, K)
        elif struct == "abs":
            self.level_emb = nn.Linear(2, D)  # level and level^2 / 16, a smooth absolute state

    def forward(self, tokens, key_mask, steps, keep_states=False, return_attn=False, pos=None):
        types, c = self.structure(tokens)
        e = self.emb(tokens)
        if self.struct == "abs":
            e = e + self.level_emb(torch.stack([c, c * c / 16.0], -1))
        L = tokens.shape[1]
        bias = self.block.attn.position_bias(L, tokens.device, pos)
        if self.struct == "rel":
            bias = add_bias(bias, self.sbias(c, types))
        h = e
        T = int(steps.max())
        states, attns = [], []
        for t in range(1, T + 1):
            h_new, A = self.block(self.ln_state(h) + e, key_mask, return_attn, bias)
            active = (t <= steps)[:, None, None]
            h = torch.where(active, h_new, h)
            if keep_states:
                states.append(h)
            if return_attn:
                attns.append(A)
        self.last_structure = (types, c)
        return h, states, attns


class PointerHeads(nn.Module):
    """Turns compiler states into Hp attention maps (the program)."""

    def __init__(self, D: int, Hp: int, family: str, dk: int = 32, struct: str = "none", K: int = 3):
        super().__init__()
        self.Hp, self.dk, self.family, self.struct = Hp, dk, family, struct
        self.ln = nn.LayerNorm(D)
        self.q = nn.Linear(D, Hp * dk)
        self.k = nn.Linear(D, Hp * dk)
        if family == "softmax":
            self.rel = RelPos(Hp)
        else:
            self.dir = nn.Linear(D, 2 * Hp)
        if struct == "rel":
            self.sbias = StructBias(Hp, K)

    def forward(self, c_state, key_mask, structure=None, pos=None):
        B, L, _ = c_state.shape
        x = self.ln(c_state)
        q = self.q(x).view(B, L, self.Hp, self.dk).transpose(1, 2)
        k = self.k(x).view(B, L, self.Hp, self.dk).transpose(1, 2)
        z = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        if self.struct == "rel":
            types, c = structure
            z = z + self.sbias(c, types)
        if self.family == "softmax":
            z = z + self.rel(L, c_state.device, pos)
            z = z.masked_fill(~key_mask[:, None, None, :], float("-inf"))
            return z.softmax(-1)
        d = self.dir(x).view(B, L, 2, self.Hp).permute(0, 3, 1, 2)
        p = torch.arange(L, device=c_state.device)
        left = (p[None, :] < p[:, None])
        z = z + torch.where(left[None, None], d[..., 0:1], d[..., 1:2])
        eye = torch.eye(L, device=c_state.device, dtype=torch.bool)
        P = torch.sigmoid(z) * key_mask[:, None, None, :] * (~eye)
        return geometric_weights(P)


class Executor(nn.Module):
    """Attention-free executor: v_t = u + MLP(u), u = v~ + sum_h A_h v~ W_h, where
    v~ is the normalized state with the token embedding added again."""

    def __init__(self, vocab: int, D: int, Hp: int, codes: bool, ff: int = 4):
        super().__init__()
        self.Hp, self.D, self.codes = Hp, D, codes
        self.emb = nn.Embedding(vocab, D)
        self.ln_state, self.ln_u = nn.LayerNorm(D), nn.LayerNorm(D)
        self.W = nn.Linear(D, Hp * D, bias=False)
        self.ln_c = nn.LayerNorm(D) if codes else None
        self.mlp = mlp(2 * D if codes else D, ff * D, D)

    def forward(self, tokens, steps, maps_fn, codes_fn=None):
        e = self.emb(tokens)
        v = e
        B, L, D = e.shape
        for t in range(1, int(steps.max()) + 1):
            A = maps_fn(t)                                        # [B, Hp, L, L]
            vt = self.ln_state(v) + e
            proj = self.W(vt).view(B, L, self.Hp, D)
            u = vt + torch.einsum("bhij,bjhd->bid", A, proj)
            inp = self.ln_u(u)
            if self.codes:
                inp = torch.cat([inp, self.ln_c(codes_fn(t))], dim=-1)
            v_new = u + self.mlp(inp)
            active = (t <= steps)[:, None, None]
            v = torch.where(active, v_new, v)
        return v


class Readout(nn.Module):
    def __init__(self, D: int, p: int):
        super().__init__()
        self.ln = nn.LayerNorm(D)
        self.ans = nn.Linear(D, p)
        self.aux = nn.Linear(D, p)

    def forward(self, h):
        x = self.ln(h)
        return self.ans(x[:, 0]), self.aux(x)


# ---------------------------------------------------------------- full models

def compiler_tokens(batch, arm: str):
    return {"vis": batch["tok_exec"], "anchor": batch["tok_anchor"], "blind": batch["tok_blind"]}[arm]


class TwoStage(nn.Module):
    def __init__(self, arm: str, vocab: int, p: int, D: int = 64, H: int = 4, Hp: int = 2,
                 family: str = "softmax", program: str = "static", exec_codes: str = "none",
                 struct: str = "none", coord: str = "given", fmt: str = "infix"):
        super().__init__()
        assert arm in ("vis", "anchor", "blind", "oracle")
        self.arm, self.program, self.exec_codes = arm, program, exec_codes
        self.Hp = Hp
        if arm == "oracle":
            assert Hp == 2 and exec_codes == "none"
        else:
            self.compiler = LoopedEncoder(vocab, D, H, family, struct, coord, fmt)
            self.pointers = PointerHeads(D, Hp, family, struct=struct)
        self.executor = Executor(vocab, D, Hp, codes=(exec_codes == "compiler"))
        self.readout = Readout(D, p)

    def oracle_maps(self, batch):
        L = batch["tok_exec"].shape[1]
        A1 = F.one_hot(batch["ptr_left"], L).float()
        A2 = F.one_hot(batch["ptr_right"], L).float()
        return torch.stack([A1, A2], dim=1)

    def compile(self, batch, steps, comp_tokens=None):
        """Returns (maps_fn, codes_fn, maps_for_inspection)."""
        if self.arm == "oracle":
            A = self.oracle_maps(batch)
            return (lambda t: A), None, A
        toks = compiler_tokens(batch, self.arm) if comp_tokens is None else comp_tokens
        mask = batch["pad_mask"]
        pos = batch.get("pos")
        if self.program == "static":
            c, _, _ = self.compiler(toks, mask, steps, pos=pos)
            A = self.pointers(c, mask, self.compiler.last_structure, pos)
            return (lambda t: A), (lambda t: c), A
        c_last, states, _ = self.compiler(toks, mask, steps, keep_states=True, pos=pos)
        st = self.compiler.last_structure
        maps = [self.pointers(s, mask, st, pos) for s in states]
        return (lambda t: maps[t - 1]), (lambda t: states[t - 1]), maps

    def forward(self, batch, steps, comp_tokens=None):
        maps_fn, codes_fn, maps = self.compile(batch, steps, comp_tokens)
        v = self.executor(batch["tok_exec"], steps, maps_fn, codes_fn if self.exec_codes == "compiler" else None)
        ans, aux = self.readout(v)
        return {"ans": ans, "aux": aux, "maps": maps}


class LoopModel(nn.Module):
    """LOOP (softmax) or the NDR-style looped baseline (geometric) over the full expression."""

    def __init__(self, vocab: int, p: int, D: int = 64, H: int = 4, family: str = "softmax",
                 step_mult: int = 2, struct: str = "none", coord: str = "given", fmt: str = "infix"):
        super().__init__()
        self.encoder = LoopedEncoder(vocab, D, H, family, struct, coord, fmt)
        self.readout = Readout(D, p)
        self.step_mult = step_mult

    def forward(self, batch, steps, return_attn=False, tokens=None):
        toks = batch["tok_exec"] if tokens is None else tokens
        h, _, attns = self.encoder(toks, batch["pad_mask"], self.step_mult * steps, return_attn=return_attn,
                                   pos=batch.get("pos"))
        ans, aux = self.readout(h)
        return {"ans": ans, "aux": aux, "attn": attns}


class StdModel(nn.Module):
    """A standard Transformer encoder with untied layers and a fixed depth."""

    def __init__(self, vocab: int, p: int, D: int = 64, H: int = 4, layers: int = 12, family: str = "softmax"):
        super().__init__()
        self.emb = nn.Embedding(vocab, D)
        self.blocks = nn.ModuleList([Block(D, H, family) for _ in range(layers)])
        self.readout = Readout(D, p)

    def forward(self, batch, steps=None, return_attn=False, tokens=None):
        toks = batch["tok_exec"] if tokens is None else tokens
        h = self.emb(toks)
        attns = []
        for blk in self.blocks:
            h, A = blk(h, batch["pad_mask"], return_attn)
            attns.append(A)
        ans, aux = self.readout(h)
        return {"ans": ans, "aux": aux, "attn": attns if return_attn else []}


def build_model(arm: str, p: int, D: int, H: int, family: str, program: str = "static",
                exec_codes: str = "none", Hp: int = 2, std_layers: int = 12, loop_mult: int = 2,
                struct: str = "none", coord: str = "given", fmt: str = "infix"):
    from .data import vocab_size
    V = vocab_size(p)
    if arm == "loop":
        return LoopModel(V, p, D, H, family, loop_mult, struct, coord, fmt)
    if arm == "std":
        return StdModel(V, p, D, H, std_layers, family)
    return TwoStage(arm, V, p, D, H, Hp, family, program, exec_codes, struct, coord, fmt)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
