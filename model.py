import math, time, json, os
from pathlib import Path
import torch
import numpy as np
from torch import nn
import torch.nn.functional as F

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
if DEVICE == 'cpu':
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "2")))
N_LAYERS, N_HEADS, DROPOUT = 2, 4, 0.1
V_BRACKETS = 35
VOCAB_SIZE = 2 * V_BRACKETS + 2
BOS_TOKEN, PAD_TOKEN = 2 * V_BRACKETS, 2 * V_BRACKETS + 1
TRAIN_DEPTH, TEST_DEPTH = 5, 10
N_TRAIN, N_VAL, N_TEST = 8000, 1000, 2000
BATCH_SIZE, N_EPOCHS, LR = 64, 20, 3e-4
SEEDS = [42, 123, 456]
WIDTH = 256
print('PyTorch', torch.__version__, 'on', DEVICE, ' | NumPy', np.__version__)
#  DATA GENERATION


def gen_seq(depth, pattern):
    types = np.random.randint(0, V_BRACKETS, size=depth)
    opens = types.tolist()

    if pattern == "sequential":
        seq = []
        for t in types:
            seq.append(t)
            seq.append(t + V_BRACKETS)
        inp = [BOS_TOKEN] + seq
        tgt = seq + [PAD_TOKEN]
        for i in range(len(tgt)):
            if i < len(seq) and seq[i] < V_BRACKETS:
                tgt[i] = -100
        tgt[-1] = -100
        return inp, tgt

    if pattern == "nested":
        closes = [t + V_BRACKETS for t in reversed(types)]
    elif pattern == "cross_serial":
        closes = [t + V_BRACKETS for t in types]
    else:
        raise ValueError(pattern)

    seq = opens + closes
    inp = [BOS_TOKEN] + seq
    tgt = seq + [PAD_TOKEN]
    for i in range(len(tgt)):
        if i < len(seq) and seq[i] < V_BRACKETS:
            tgt[i] = -100
    tgt[-1] = -100
    return inp, tgt


def make_dataset(n, depth, pattern):
    xs, ys = [], []
    for _ in range(n):
        x, y = gen_seq(depth, pattern)
        xs.append(x); ys.append(y)
    ml = max(len(x) for x in xs)
    for i in range(len(xs)):
        pad = ml - len(xs[i])
        xs[i] += [PAD_TOKEN] * pad
        ys[i] += [-100] * pad
    return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)
#  POSITIONAL ENCODINGS


# ---------- RoPE ----------
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000.0):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv)

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        f = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat([f, f], dim=-1)
        return emb.cos()[None, None], emb.sin()[None, None]   # (1,1,T,d)

def _rot_half(x):
    a, b = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat([-b, a], dim=-1)

def apply_rope(q, k, cos, sin):
    return q * cos + _rot_half(q) * sin, k * cos + _rot_half(k) * sin

# ---------- polynomial bias family ----------
def _alibi_slopes(n_heads):
    def _pow2(n):
        s = 2 ** (-(2 ** -(math.log2(n) - 3)))
        return [s * s ** i for i in range(n)]
    if math.log2(n_heads).is_integer():
        return _pow2(n_heads)
    cp = 2 ** math.floor(math.log2(n_heads))
    sl = _pow2(cp) + _pow2(2 * cp)[0::2][: n_heads - cp]
    return sl

POLY_EXP = {"alibi": 1, "quadrify": 2, "cubify": 3, "quartify": 4}

def poly_bias(seq_len, n_heads, exp, device):
    """−m_h · |i−j|^p  with distance normalisation for p>1."""
    slopes = torch.tensor(_alibi_slopes(n_heads), device=device, dtype=torch.float32)
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    d = (pos[:, None] - pos[None, :]).abs()
    dp = d.pow(exp)
    if exp > 1:
        dp = dp / max(seq_len - 1, 1) ** (exp - 1)
    return -slopes[:, None, None] * dp[None]           # (H, T, T)

#  TRANSFORMER

class MHA(nn.Module):
    def __init__(self, d, h, pos_type, drop=0.1):
        super().__init__()
        self.h, self.hd, self.pt = h, d // h, pos_type
        self.qkv  = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(drop)
        self.rope = RotaryEmbedding(self.hd) if pos_type in ("rope", "rope_abs") else None

    def forward(self, x, bias=None):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.rope is not None:
            cos, sin = self.rope(T, x.device)
            q, k = apply_rope(q, k, cos[:, :, :T, :self.hd],
                                     sin[:, :, :T, :self.hd])
        att = (q @ k.transpose(-2, -1)) * self.hd ** -0.5
        if bias is not None:
            att = att + bias[:, :T, :T]
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), 1)
        att = att.masked_fill(mask[None, None], float("-inf"))
        att = self.drop(F.softmax(att, dim=-1))
        out = (att @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, d, h, pt, drop=0.1):
        super().__init__()
        self.ln1  = nn.LayerNorm(d)
        self.attn = MHA(d, h, pt, drop)
        self.ln2  = nn.LayerNorm(d)
        self.mlp  = nn.Sequential(
            nn.Linear(d, 4 * d), nn.GELU(),
            nn.Linear(4 * d, d), nn.Dropout(drop))

    def forward(self, x, bias=None):
        x = x + self.attn(self.ln1(x), bias)
        return x + self.mlp(self.ln2(x))


class BracketLM(nn.Module):
    def __init__(self, V, d, h, nl, pt, drop=0.1):
        super().__init__()
        self.pt, self.h = pt, h
        self.tok = nn.Embedding(V, d)
        self.pos = nn.Embedding(512, d) if pt in ("rope_abs", "abs") else None
        self.blocks = nn.ModuleList([Block(d, h, pt, drop) for _ in range(nl)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, V, bias=False)
        self.poly_exp = POLY_EXP.get(pt)
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def nparams(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x):
        B, T = x.shape
        h = self.tok(x)
        if self.pos is not None:
            h = h + self.pos(torch.arange(T, device=x.device))
        bias = poly_bias(T, self.h, self.poly_exp, x.device) if self.poly_exp else None
        for blk in self.blocks:
            h = blk(h, bias)
        return self.head(self.ln(h))
