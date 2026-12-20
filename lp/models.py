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
        self.cap = 0  # test-time switch: > 0 treats every offset beyond cap as offset cap

    def forward(self, L: int, device, pos: torch.Tensor | None = None) -> torch.Tensor:
        if pos is None:
            p = torch.arange(L, device=device)
            rel = (p[None, :] - p[:, None])[None]             # [1, L, L], [i, j] = j - i
        else:
            rel = pos[:, None, :] - pos[:, :, None]           # [B, L, L]
        if self.cap:
            rel = rel.clamp(-self.cap, self.cap)
        b = self.bias(t5_bucket(rel, self.num_buckets, self.max_distance)).permute(0, 3, 1, 2)
        if self.slope_raw is not None:
            b = b - F.softplus(self.slope_raw)[None, :, None, None] * rel.abs().float()[:, None]
        return b  # [1 or B, H, L, L]


class StructBias(nn.Module):
    """Depth-relative bias: table[h, direction, clamp(c_j - c_i, -K, K), type_j], with
    linear interpolation between integer differences (for a learned, real-valued counter)."""

    def __init__(self, H: int, K: int = 3, qtype: bool = False, init: float = 0.0):
        super().__init__()
        self.H, self.K, self.qtype = H, K, qtype
        self.nb = 2 * K + 2  # one spare slot so interpolation at +K stays in range
        shape = (H, N_TYPES, 3, self.nb, N_TYPES) if qtype else (H, 3, self.nb, N_TYPES)
        self.table = nn.Parameter(torch.full(shape, float(init)))
        self.shape = "none"  # shape prior on the depth-difference axis (train- or test-time switch)

    def closed(self) -> torch.Tensor:
        """The table under a shape prior along the depth-difference axis (dim -2). Both priors only
        lower entries. shallow: an entry is no larger than the entry one level less shallow, so moving
        to shallower keys never raises the match logit. unimodal: every slice is non-increasing away
        from its largest entry (in both directions)."""
        t = self.table
        if self.shape == "none":
            return t
        K = self.K
        cols = [t[..., b, :] for b in range(t.shape[-2])]
        out = list(cols)
        if self.shape in ("shallow", "root"):
            flip = False
            if self.shape == "root" and self.qtype:
                # orient the prior by the learned program instead of by the sign of the coordinate (a learned
                # counter may count depth with either sign): CLS has a child and no parent, so the bin where
                # its strongest match with an operator on its right lies is the children's side
                P = torch.sigmoid(t.detach())[:, 1, 2, :2 * K + 1, 4]     # [H, bins]: CLS, right, operator keys
                flip = int(P.max(0).values.argmax()) < K
            if not flip:
                for b in range(K - 1, -1, -1):  # bin K is a difference of 0; bins below it are shallower keys
                    out[b] = torch.minimum(cols[b], out[b + 1])
            else:
                for b in range(K + 1, 2 * K + 1):
                    out[b] = torch.minimum(cols[b], out[b - 1])
            return torch.stack(out, -2)
        if self.shape == "unimodal":
            n = 2 * K + 1
            m = t[..., :n, :].argmax(-2)
            for b in range(n - 2, -1, -1):
                out[b] = torch.where(b < m, torch.minimum(cols[b], out[b + 1]), cols[b])
            for b in range(1, n):
                out[b] = torch.where(b > m, torch.minimum(cols[b], out[b - 1]), out[b])
            return torch.stack(out, -2)
        raise ValueError(f"unknown shape prior {self.shape}")

    def forward(self, c: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        B, L = c.shape
        K = self.K
        d = (c[:, None, :] - c[:, :, None]).clamp(-K, K) + K          # [B, i, j] in [0, 2K]
        lo = d.floor().long().clamp(0, 2 * K)
        frac = (d - lo.float()).clamp(0, 1)
        ar = torch.arange(L, device=c.device)
        direction = torch.where(ar[None, :] < ar[:, None], 0, torch.where(ar[None, :] == ar[:, None], 1, 2))
        kt = types[:, None, :].expand(B, L, L)
        if self.qtype:  # the query's own token type also indexes the table
            base = (types[:, :, None] * 3 + direction[None]) * self.nb
        else:
            base = direction[None] * self.nb
        idx_lo = (base + lo) * N_TYPES + kt
        idx_hi = (base + lo + 1) * N_TYPES + kt
        flat = self.closed().reshape(self.H, -1)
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
    def __init__(self, D: int, H: int, content: bool = True):
        super().__init__()
        self.H, self.dh, self.content = H, D // H, content
        self.qkv = nn.Linear(D, 3 * D)
        self.o = nn.Linear(D, D)
        self.rel = RelPos(H)

    def position_bias(self, L, device, pos=None):
        return self.rel(L, device, pos)

    def fixed_weights(self, bias, key_mask):
        """Content-free attention: the weights depend only on the bias, so compute them once."""
        return bias.masked_fill(~key_mask[:, None, None, :], float("-inf")).softmax(-1)

    def forward(self, x, key_mask, return_attn=False, bias=None, A_fixed=None):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        if A_fixed is not None:
            out = (A_fixed @ v).transpose(1, 2).reshape(B, L, D)
            return self.o(out), (A_fixed if return_attn else None)
        if bias is None:
            bias = self.position_bias(L, x.device)
        logits = (q @ k.transpose(-1, -2) / math.sqrt(self.dh) if self.content else 0.0) + bias
        logits = logits.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        A = logits.softmax(-1)
        out = (A @ v).transpose(1, 2).reshape(B, L, D)
        return self.o(out), (A if return_attn else None)


class GeometricAttention(nn.Module):
    def __init__(self, D: int, H: int, content: bool = True):
        super().__init__()
        self.H, self.dh, self.content = H, D // H, content
        self.qkv = nn.Linear(D, 3 * D)
        self.o = nn.Linear(D, D)
        self.dir = nn.Linear(D, 2 * H)  # query-dependent bias for keys on the left and right

    def position_bias(self, L, device, pos=None):
        return None  # geometric attention uses order, not distances

    def probs(self, q, k, x, key_mask, bias=None):
        B, H, L, _ = q.shape
        if self.content:
            z = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
            d = self.dir(x).view(B, L, 2, H).permute(0, 3, 1, 2)      # [B, H, L, 2]
            pos = torch.arange(L, device=x.device)
            left = (pos[None, :] < pos[:, None])                      # [i, j]: j left of i
            z = z + torch.where(left[None, None], d[..., 0:1], d[..., 1:2])
        else:  # content-free: match probabilities come from the structural bias alone
            z = torch.zeros(B, H, L, L, device=x.device)
        if bias is not None:
            z = z + bias
        P = torch.sigmoid(z)
        eye = torch.eye(L, device=x.device, dtype=torch.bool)
        return P * key_mask[:, None, None, :] * (~eye)

    def fixed_weights(self, bias, key_mask):
        L = bias.shape[-1]
        eye = torch.eye(L, device=bias.device, dtype=torch.bool)
        return geometric_weights(torch.sigmoid(bias) * key_mask[:, None, None, :] * (~eye))

    def forward(self, x, key_mask, return_attn=False, bias=None, A_fixed=None):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        if A_fixed is not None:
            out = (A_fixed @ v).transpose(1, 2).reshape(B, L, D)
            return self.o(out), (A_fixed if return_attn else None)
        A = geometric_weights(self.probs(q, k, x, key_mask, bias))
        out = (A @ v).transpose(1, 2).reshape(B, L, D)
        return self.o(out), (A if return_attn else None)


def mlp(din: int, dhid: int, dout: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(din, dhid), nn.GELU(), nn.Linear(dhid, dout))


class Block(nn.Module):
    """Pre-norm block. The geometric family adds the NDR copy gate."""

    def __init__(self, D: int, H: int, family: str = "softmax", ff: int = 4, content: bool = True):
        super().__init__()
        self.family = family
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.attn = (SoftmaxAttention(D, H, content) if family == "softmax"
                     else GeometricAttention(D, H, content))
        self.ff = mlp(D, ff * D, D)
        if family == "geometric":
            self.gate = nn.Linear(D, D)
            nn.init.constant_(self.gate.bias, -3.0)

    def forward(self, x, key_mask, return_attn=False, bias=None, A_fixed=None):
        a, A = self.attn(self.ln1(x), key_mask, return_attn, bias, A_fixed)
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
                 coord: str = "given", fmt: str = "infix", K: int = 3, qtype: bool = False,
                 content: bool = True):
        super().__init__()
        assert content or struct == "rel", "content-free attention needs the structural bias"
        self.emb = nn.Embedding(vocab, D)
        self.block = Block(D, H, family, content=content)
        self.content = content
        self.ln_state = nn.LayerNorm(D)
        self.struct = struct
        self.structure = Structure(struct, coord, fmt)
        if struct == "rel":
            self.sbias = StructBias(H, K, qtype=qtype)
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
        A_fixed = None
        if not self.content:  # structure-only attention: one set of weights serves every step
            if self.block.family == "geometric" and bias is not None and self.struct == "rel":
                bias = self.sbias(c, types)  # geometric attention takes no position bias
            A_fixed = self.block.attn.fixed_weights(bias, key_mask)
        h = e
        T = int(steps.max())
        states, attns = [], []
        for t in range(1, T + 1):
            h_new, A = self.block(self.ln_state(h) + e, key_mask, return_attn, bias, A_fixed)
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


class StructPointer(nn.Module):
    """Structure-only pointer heads (SOP): the program is a function of token types and
    nesting levels alone, with no content path. Each head has a table indexed by the query's
    type, the direction, the clamped level difference and the key's type.
      geometric  p_ij = sigmoid(table[...]); weights pick the nearest key that matches
                 (geometric_weights), so no distance enters and nothing grows with length.
      softmax    softmax over table[...] minus a linear distance penalty whose slope is
                 learned per head and query type.
    A row may match nothing (geometric), in which case it sends and receives no value."""

    def __init__(self, Hp: int, K: int = 3, attn: str = "geometric", rows: str = "all", st: bool = False,
                 init: float = 0.0, st_mode: str = "threshold", mask: str = "none"):
        super().__init__()
        assert not st or attn == "geometric", "straight-through programs are implemented for nearest match"
        self.Hp, self.attn, self.rows, self.st, self.st_mode, self.mask = Hp, attn, rows, st, st_mode, mask
        self.sharp = 1.0  # test-time switch: multiplies every table entry (> 1 makes matches more decisive)
        self.shift = 0.0  # test-time switch: subtracted from every table entry (> 0 turns weak matches off)
        # init < 0: a relation that training never reaches stays a non-match (p = sigmoid(init) < 1/2)
        self.sbias = StructBias(Hp, K, qtype=True, init=init)
        if attn == "softmax":
            self.slope_raw = nn.Parameter(torch.full((Hp, N_TYPES), -3.0))

    def forward(self, structure, key_mask):
        types, c = structure
        A = self._maps(types, c, key_mask)
        if self.rows == "ops":  # only operators and CLS receive values; other rows send nothing
            A = A * ((types == 4) | (types == 1)).float()[:, None, :, None]
        return A

    def _maps(self, types, c, key_mask):
        z = self.sbias(c, types) * self.sharp - self.shift                # [B, Hp, L, L]
        L = c.shape[1]
        if self.mask == "deeper":  # operator rows never match a shallower key (children are nested inside)
            shallower = (c[:, None, :] < c[:, :, None]) & (types == 4)[:, :, None]
            z = z.masked_fill(shallower[:, None], -30.0)
        if self.attn == "softmax":
            ar = torch.arange(L, device=c.device)
            dist = (ar[None, :] - ar[:, None]).abs().float()
            slope = F.softplus(self.slope_raw)[:, types].permute(1, 0, 2)  # [B, Hp, L] per query
            z = z - slope[..., None] * dist[None, None]
            z = z.masked_fill(~key_mask[:, None, None, :], float("-inf"))
            return z.softmax(-1)
        eye = torch.eye(L, device=c.device, dtype=torch.bool)
        P = torch.sigmoid(z) * key_mask[:, None, None, :] * (~eye)
        A = geometric_weights(P)
        if self.st:
            # discrete program, gradients through the soft weights (straight-through). threshold: each
            # row takes the nearest key whose match probability is at least one half (or nothing);
            # argmax: each row takes the key with the largest soft weight (nothing if the row's soft
            # weights sum to less than one half), so the switch from soft to discrete is continuous
            if self.st_mode == "argmax":
                A_hard = harden(A.detach())
            else:
                A_hard = geometric_weights((P >= 0.5).float() * key_mask[:, None, None, :] * (~eye))
            A = A + (A_hard - A).detach()
        return A


def harden(A: torch.Tensor) -> torch.Tensor:
    """Test-time hard program: each row keeps only its largest weight, set to 1, and a row
    whose weights sum to less than one half sends nothing."""
    keep = (A.sum(-1, keepdim=True) > 0.5).float()
    return F.one_hot(A.argmax(-1), A.shape[-1]).float() * keep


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


class CircuitExecutor(nn.Module):
    """Semantically rigid executor (exploratory, 20 December): a probabilistic circuit, or a tensor
    network contracted along the program. Every position holds a distribution over the p values.
    Operands hold their own value; brackets and padding hold the uniform distribution. At each
    step an operator combines the distributions that its two program heads bring (l from head 0,
    r from head 1) with a learned table for its operator symbol:
        q_i(z) = sum_{x, y} l_i(x) r_i(y) softmax_z(W_op[x, y, z]).
    CLS takes the average of what its two heads bring. A program row whose weights sum to s < 1
    adds (1 - s) of the uniform distribution (no information). Nothing else is learned, so the
    executor cannot adapt to a wrong or blurred program: only the true parse makes the loss small."""

    def __init__(self, p: int):
        super().__init__()
        self.p = p
        self.W = nn.Parameter(0.1 * torch.randn(3, p, p, p))

    def forward(self, tokens, steps, maps_fn):
        B, L = tokens.shape
        p = self.p
        uni = torch.full((B, L, p), 1.0 / p, device=tokens.device)
        digit = (tokens >= DIGIT0) & (tokens < DIGIT0 + p)
        q0 = torch.where(digit[..., None], F.one_hot((tokens - DIGIT0).clamp(0, p - 1), p).float(), uni)
        is_op = (tokens == ADD) | (tokens == SUB) | (tokens == MUL)
        opi = torch.where(tokens == SUB, 1, torch.where(tokens == MUL, 2, 0))
        is_cls = tokens == CLS
        Wz = self.W.softmax(-1)                                       # [3, x, y, z]
        q = q0
        for t in range(1, int(steps.max()) + 1):
            A = maps_fn(t)                                             # [B, Hp, L, L]
            l = A[:, 0] @ q + (1 - A[:, 0].sum(-1, keepdim=True)).clamp(min=0) * uni
            r = A[:, 1] @ q + (1 - A[:, 1].sum(-1, keepdim=True)).clamp(min=0) * uni
            lr = l[..., :, None] * r[..., None, :]                     # [B, L, x, y]
            out = torch.einsum("blxy,kxyz->blkz", lr, Wz)              # every operator's table
            out = out.gather(2, opi[:, :, None, None].expand(B, L, 1, p)).squeeze(2)
            q_new = torch.where(is_op[..., None], out, q0)
            q_new = torch.where(is_cls[..., None], 0.5 * (l + r), q_new)
            active = (t <= steps)[:, None, None]
            q = torch.where(active, q_new, q)
        return q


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
                 struct: str = "none", coord: str = "given", fmt: str = "infix",
                 sop_attn: str = "geometric", comp_steps: int = 0, ptr_family: str | None = None,
                 sop_rows: str = "all", sop_st: bool = False, sop_init: float = 0.0,
                 sop_st_mode: str = "threshold", sop_mask: str = "none", executor: str = "mlp"):
        super().__init__()
        assert arm in ("vis", "anchor", "blind", "oracle", "sop")
        self.arm, self.program, self.exec_codes = arm, program, exec_codes
        self.Hp = Hp
        self.comp_steps = comp_steps   # > 0: the compiler runs min(T, comp_steps) steps
        self.hard_maps = False         # test-time switch: see harden()
        if arm == "oracle":
            assert Hp == 2 and exec_codes == "none"
        elif arm == "sop":
            assert program == "static" and exec_codes == "none"
            self.structure = Structure("rel", coord, fmt)
            self.pointers = StructPointer(Hp, attn=sop_attn, rows=sop_rows, st=sop_st, init=sop_init,
                                          st_mode=sop_st_mode, mask=sop_mask)
        else:
            self.compiler = LoopedEncoder(vocab, D, H, family, struct, coord, fmt)
            # ptr_family lets the pointer heads select differently from the compiler's attention
            self.pointers = PointerHeads(D, Hp, ptr_family or family, struct=struct)
        self.exec_kind = executor
        if executor == "circuit":
            assert Hp == 2 and exec_codes == "none"
            self.executor = CircuitExecutor(p)
        else:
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
        mask = batch["pad_mask"]
        if self.arm == "sop":
            A = self.pointers(self.structure(batch["tok_exec"]), mask)
            if self.hard_maps:
                A = harden(A)
            return (lambda t: A), None, A
        toks = compiler_tokens(batch, self.arm) if comp_tokens is None else comp_tokens
        pos = batch.get("pos")
        csteps = steps.clamp(max=self.comp_steps) if self.comp_steps else steps
        if self.program == "static":
            c, _, _ = self.compiler(toks, mask, csteps, pos=pos)
            A = self.pointers(c, mask, self.compiler.last_structure, pos)
            if self.hard_maps:
                A = harden(A)
            return (lambda t: A), (lambda t: c), A
        c_last, states, _ = self.compiler(toks, mask, csteps, keep_states=True, pos=pos)
        st = self.compiler.last_structure
        maps = [self.pointers(s, mask, st, pos) for s in states]
        if self.hard_maps:
            maps = [harden(A) for A in maps]
        last = len(maps)
        return (lambda t: maps[min(t, last) - 1]), (lambda t: states[min(t, last) - 1]), maps

    def forward(self, batch, steps, comp_tokens=None):
        maps_fn, codes_fn, maps = self.compile(batch, steps, comp_tokens)
        if self.exec_kind == "circuit":
            q = self.executor(batch["tok_exec"], steps, maps_fn)
            logq = (q + 1e-6).log()
            return {"ans": logq[:, 0], "aux": logq, "maps": maps}
        v = self.executor(batch["tok_exec"], steps, maps_fn, codes_fn if self.exec_codes == "compiler" else None)
        ans, aux = self.readout(v)
        return {"ans": ans, "aux": aux, "maps": maps}


class LoopModel(nn.Module):
    """LOOP (softmax) or the NDR-style looped baseline (geometric) over the full expression."""

    def __init__(self, vocab: int, p: int, D: int = 64, H: int = 4, family: str = "softmax",
                 step_mult: int = 2, struct: str = "none", coord: str = "given", fmt: str = "infix",
                 qtype: bool = False, content: bool = True):
        super().__init__()
        self.encoder = LoopedEncoder(vocab, D, H, family, struct, coord, fmt, qtype=qtype, content=content)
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
                struct: str = "none", coord: str = "given", fmt: str = "infix",
                sop_attn: str = "geometric", comp_steps: int = 0, qtype: bool = False,
                content: bool = True, ptr_family: str | None = None, sop_rows: str = "all",
                sop_st: bool = False, sop_init: float = 0.0, sop_st_mode: str = "threshold",
                sop_mask: str = "none", executor: str = "mlp"):
    from .data import vocab_size
    V = vocab_size(p)
    if arm == "loop":
        return LoopModel(V, p, D, H, family, loop_mult, struct, coord, fmt, qtype, content)
    if arm == "std":
        return StdModel(V, p, D, H, std_layers, family)
    return TwoStage(arm, V, p, D, H, Hp, family, program, exec_codes, struct, coord, fmt,
                    sop_attn, comp_steps, ptr_family, sop_rows, sop_st, sop_init, sop_st_mode, sop_mask,
                    executor)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
