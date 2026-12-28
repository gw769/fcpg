"""The three networks: the reader (FCPG), the Actor and the world model (LeWM).

All of them receive the same history, Past: the images and the executed motion of the last 1.5 s. Positions are those of
the seven joints (rad) and the gripper opening (m). Commands are issued at 10 Hz; a new observation follows after five
of them.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from . import vision

ARM, JOINTS, BLOCK, HORIZON, DT = 7, 8, 5, 40, 0.1
# wrist and external camera; number of stored images of each and of completed action segments
CAMERAS = 2
FRAMES = 3
BLOCKS = 3


@dataclass
class Past:
    """A batch of histories with n = 0..3 completed action segments, oldest first."""
    pictures: torch.Tensor                 # [B, n + 1, 2, 300, 1024]: patches of both images, the newest last
    q: torch.Tensor                        # [B, n + 1, 8]: joint positions at capture time
    commands: torch.Tensor                 # [B, n, 5, 8]
    # [B, n, 6, 8]: joint positions before the first command and after each of them
    paths: torch.Tensor
    words: torch.Tensor                    # [B, T]: the instruction

    @property
    def n(self):
        return self.commands.shape[1]


def two_layers(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))


class Joints(nn.Module):
    """Normalization of the proprioceptive state: the range of every joint, and its typical increment within 0.1 s."""

    def __init__(self, lower, upper, step):
        super().__init__()
        for name, x in dict(lower=lower, upper=upper, step=step).items():
            self.register_buffer(name, torch.as_tensor(x, dtype=torch.float32).clone())

    def scaled(self, q):
        """-> -1 at the lower limit, 1 at the upper"""
        return (q.float() - self.lower) / (self.upper - self.lower) * 2 - 1


class Read(nn.Module):
    """Attention in which the encoding of a patch is added to its key but not to its value."""

    def __init__(self, dim=192, heads=6):
        super().__init__()
        self.heads = heads
        self.norm_ask, self.norm_seen = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ask, self.key, self.value, self.out = (nn.Linear(dim, dim) for _ in range(4))
        self.ff = nn.Sequential(nn.LayerNorm(dim), *two_layers(dim, 4 * dim, dim))

    def forward(self, x, seen, address):
        seen, split = self.norm_seen(seen), lambda t: t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        y = F.scaled_dot_product_attention(split(self.ask(self.norm_ask(x))), split(self.key(seen) + address),
            split(self.value(seen)))
        x = x + self.out(y.transpose(1, 2).flatten(2))
        return x + self.ff(x)


class Reader(Joints):
    """FCPG reader. For each camera, 32 queries attend to the patches of its last three images. The queries are
    conditioned on the instruction and on the current joint positions. The encoding of a patch comprises its position
    in the image, the joint positions at capture time, the joint displacement since then, and its age: a previously
    observed object can thus be localized relative to the current arm configuration. The gripper opening is excluded."""

    def __init__(self, lower, upper, step, vocabulary, questions=32, dim=192):
        super().__init__(lower, upper, step)
        self.features = nn.Linear(vision.FEATURE_DIM, dim)
        self.patch = nn.Linear(2, dim)
        self.shape = (CAMERAS, questions, dim)
        self.questions = nn.Parameter(0.02 * torch.randn(self.shape))
        self.words = nn.Embedding(vocabulary, dim, padding_idx=0)
        self.task = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, CAMERAS * questions * dim))
        self.pose, self.address = two_layers(ARM, dim, CAMERAS * questions * dim), two_layers(2 * ARM + 5, 64, dim)
        self.layers = nn.ModuleList(Read(dim) for _ in range(2))
        self.register_buffer("xy", vision.patch_xy(), persistent=False)

    def forward(self, past, last=0):
        """-> [B, 2, 32, 192]. last=1 omits the newest image: the observation expected from the current configuration"""
        end = past.n + 1 - last
        begin = max(0, end - FRAMES)
        f, b, here = end - begin, len(past.q), dict(device=past.q.device)
        now, at = self.scaled(past.q[:, -1])[:, :ARM], self.scaled(past.q[:, begin:end])[..., :ARM]
        moved, age = (now[:, None] - at) / 2, torch.log1p(DT * BLOCK * (past.n - torch.arange(begin, end, **here)))
        spread = lambda t, *axes: t[axes].expand(b, CAMERAS, f, vision.PATCHES, -1)
        al, no = slice(None), None
        address = self.address(torch.cat((spread(at, al, no, al, no), spread(moved, al, no, al, no),
            spread(age[:, None], no, no, al, no), spread(torch.eye(CAMERAS, **here), no, al, no, no),
            spread(self.xy, no, no, no)), -1)).flatten(2, 3).flatten(0, 1)
        seen = past.pictures[:, begin:end].transpose(1, 2).flatten(2, 3).flatten(0, 1).float()
        seen = self.features(F.layer_norm(seen, seen.shape[-1:])) + self.patch(self.xy).repeat(f, 1)
        there = (past.words != 0).float()[..., None]
        task = (self.words(past.words) * there).sum(1) / there.sum(1)
        x = (self.questions + (self.task(task) + self.pose(now)).unflatten(-1, self.shape)).flatten(0, 1)
        for layer in self.layers:
            x = layer(x, seen, address)
        return x.unflatten(0, (b, CAMERAS))


class Encode(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm1, self.norm2, self.drop = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.Dropout(dropout)
        self.attend = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.ff = two_layers(dim, 4 * dim, dim)

    def forward(self, x, empty):
        y = self.norm1(x)
        x = x + self.drop(self.attend(y, y, y, key_padding_mask=empty, need_weights=False)[0])
        return x + self.drop(self.ff(self.norm2(x)))


class Decode(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm1, self.norm2, self.norm3, self.norm_seen = (nn.LayerNorm(dim) for _ in range(4))
        self.drop = nn.Dropout(dropout)
        self.attend, self.look = (nn.MultiheadAttention(dim, heads, dropout, batch_first=True) for _ in range(2))
        self.ff = two_layers(dim, 4 * dim, dim)

    def forward(self, x, seen, empty):
        y, seen = self.norm1(x), self.norm_seen(seen)
        x = x + self.drop(self.attend(y, y, y, need_weights=False)[0])
        x = x + self.drop(self.look(self.norm2(x), seen, seen, key_padding_mask=empty, need_weights=False)[0])
        return x + self.drop(self.ff(self.norm3(x)))


class Actor(Joints):
    """Predicts the next forty commands (4 s) from the output of the reader, its change due to the newest image, the
    joint positions and the instruction. The gripper opening is not an input; the gripper command is absolute, the
    arm commands are increments relative to the current position."""

    def __init__(self, lower, upper, step, vocabulary, dim=384, layers=4, dropout=0.1, read=192):
        super().__init__(lower, upper, step)
        self.words = nn.Embedding(vocabulary, dim, padding_idx=0)
        self.word_place = nn.Parameter(0.02 * torch.randn(1, 64, dim))
        self.seen = nn.Sequential(nn.LayerNorm(2 * read), *two_layers(2 * read, dim, dim))
        self.camera = nn.Parameter(0.02 * torch.randn(1, CAMERAS, 1, dim))
        self.flags, self.joints = nn.Linear(3, dim), two_layers(ARM, dim, dim)
        self.context = nn.ModuleList(Encode(dim, dim // 32, dropout) for _ in range(layers))
        self.query, self.time = nn.Parameter(0.02 * torch.randn(1, HORIZON, dim)), nn.Linear(2, dim)
        self.layers = nn.ModuleList(Decode(dim, dim // 32, dropout) for _ in range(layers))
        self.norm, self.out = nn.LayerNorm(dim), nn.Linear(dim, JOINTS)
        nn.init.normal_(self.out.weight, std=0.005)
        nn.init.zeros_(self.out.bias)

    def forward(self, past, now, before=None):
        """now, before [B, 2, 32, 192]: the output of the reader with and without the newest image (None: it is the
        first one) -> [B, 40, 8]"""
        q, b = past.q[:, -1], len(now)
        change = torch.zeros_like(now) if before is None else now - before
        flags = now.new_tensor((1.0, 1.0, float(before is not None)), dtype=torch.float32)
        seen = self.seen(torch.cat((now, change), -1)) + self.flags(flags) + self.camera
        said = self.words(past.words) + self.word_place[:, :past.words.shape[1]]
        known = torch.cat((seen.flatten(1, 2), self.joints(self.scaled(q)[:, :ARM])[:, None], said), 1)
        empty = torch.cat((torch.zeros(b, seen.shape[1] * seen.shape[2] + 1, dtype=torch.bool, device=q.device),
            past.words == 0), 1)
        for layer in self.context:
            known = layer(known, empty)
        t = DT * torch.arange(HORIZON, device=q.device, dtype=torch.float32)
        x = (self.query + self.time(torch.stack((t, t.clamp(max=DT)), -1))).expand(b, -1, -1)
        for layer in self.layers:
            x = layer(x, known, empty)
        y = self.out(self.norm(x)).float()
        middle, half = (self.upper + self.lower) / 2, (self.upper - self.lower) / 2
        arm, jaw = q[:, None, :ARM] + y[..., :ARM].cumsum(1), middle[ARM:] + half[ARM:] * y[..., ARM:]
        return torch.maximum(torch.minimum(torch.cat((arm, jaw), -1), self.upper), self.lower)


class Foresee(nn.Module):
    def __init__(self, dim=384, heads=8, dropout=0.1):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(dim) for _ in range(3))
        self.attend, self.look = (nn.MultiheadAttention(dim, heads, dropout, batch_first=True) for _ in range(2))
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim),
            nn.Dropout(dropout))

    def forward(self, x, seen, later):
        y = self.norm1(x)
        x = x + self.attend(y, y, y, attn_mask=later, need_weights=False)[0]
        x = x + self.look(self.norm2(x), seen, seen, need_weights=False)[0]
        return x + self.ff(self.norm3(x))


class LeWM(Joints):
    """World model: predicts the actual joint positions after each of the given commands. They differ from the commands
    when the arm lags behind, is blocked, or holds an object in the gripper; the prediction is conditioned on the
    motion of the last action segments and on all patches of the last three images of both cameras."""

    def __init__(self, lower, upper, step, dim=384, layers=4):
        super().__init__(lower, upper, step)
        self.see = nn.Linear(vision.FEATURE_DIM, dim)
        self.patch = nn.Parameter(0.02 * torch.randn(1, 1, 1, vision.PATCHES, dim))
        self.camera = nn.Parameter(0.02 * torch.randn(1, CAMERAS, 1, 1, dim))
        self.frame = nn.Parameter(0.02 * torch.randn(1, 1, FRAMES, 1, dim))
        self.moved = two_layers(3 * JOINTS + 1, dim, 2 * dim)
        self.history = two_layers(BLOCKS * (JOINTS + BLOCK * (3 * JOINTS + 1)), dim, dim)
        self.query, self.command = nn.Parameter(0.02 * torch.randn(1, HORIZON, dim)), nn.Linear(2 * JOINTS + 2, dim)
        self.layers = nn.ModuleList(Foresee(dim) for _ in range(layers))
        self.norm, self.response, self.scale = nn.LayerNorm(dim), nn.Linear(dim, JOINTS), nn.Linear(dim, JOINTS)
        for x in (self.moved[-1].weight, self.moved[-1].bias, self.response.bias):
            nn.init.zeros_(x)
        nn.init.normal_(self.response.weight, std=0.005)

    def what_happened(self, past):
        """-> [B, 3 * 133]: numerical encoding of every completed action segment; zeros where there is none"""
        c, p = past.commands, past.paths
        steps = (torch.diff(torch.cat((p[:, :, :1], c), 2), dim=2), torch.diff(p, dim=2), p[:, :, 1:] - c)
        x = torch.cat((self.scaled(p[:, :, 0]), *((s / self.step).flatten(2) for s in steps),
            torch.full_like(c[..., 0], DT).log1p()), -1)
        return torch.cat((x.new_zeros(len(x), BLOCKS - past.n, x.shape[-1]), x), 1).flatten(1)

    def forward(self, past, commands):
        """commands [B, K, 8] -> joint positions now and after each command [B, K + 1, 8], predicted uncertainty [B, K,
        8], and the last-layer embeddings [B, K, 384]"""
        b, k = commands.shape[:2]
        here, now, at = dict(device=commands.device), self.scaled(past.q[:, -1]), self.scaled(past.q[:, -FRAMES:])
        f = at.shape[1]
        t = DT * torch.arange(1, k + 1, dtype=torch.float32, **here)
        wide = lambda x: x[None].expand(b, *x.shape)
        x = torch.cat((now[:, None].expand(-1, k, -1), self.scaled(commands),
            wide(torch.stack((t, torch.full_like(t, DT)), -1))), -1)
        x = self.query[:, :k] + self.command(x) + self.history(self.what_happened(past))[:, None]
        age = torch.log1p(DT * BLOCK * torch.arange(f - 1, -1, -1, dtype=torch.float32, **here))
        since = torch.cat((at, now[:, None].expand_as(at), now[:, None] - at, wide(age[:, None])), -1)
        gain, shift = self.moved(since)[:, None, :, None].chunk(2, -1)
        seen = self.see(past.pictures[:, -FRAMES:].transpose(1, 2).float())
        seen = seen + self.patch + self.camera + self.frame[:, :, -f:]
        seen = ((1 + gain) * seen + shift).flatten(1, 3)
        later = torch.ones(k, k, dtype=torch.bool, **here).triu(1)         # causal: no attention to later commands
        for layer in self.layers:
            x = layer(x, seen, later)
        y = self.norm(x)
        path = commands + self.response(y).float() * self.step
        return torch.cat((past.q[:, -1:], path), 1), (F.softplus(self.scale(y).float()) + 1e-4) * self.step, x


class Words:
    """Tokens of the instruction: 0 padding, 1 a word outside the vocabulary, 2 begin, 3 end."""

    def __init__(self, words):
        self.words, self.at = list(words), {w: i for i, w in enumerate(words)}

    def __call__(self, texts, device="cpu"):
        import re
        rows = [[2, *(self.at.get(w, 1) for w in re.findall(r"[a-z0-9]+|[^\s]", t.casefold())), 3] for t in texts]
        out = torch.zeros(len(rows), max(map(len, rows)), dtype=torch.long, device=device)
        for i, r in enumerate(rows):
            out[i, :len(r)] = torch.tensor(r, device=device)
        return out


class Policy(nn.Module):
    """Reader and Actor"""

    def __init__(self, words, lower, upper, step):
        super().__init__()
        self.settings = dict(words=list(words), lower=list(lower), upper=list(upper), step=list(step))
        self.reader, self.actor = Reader(lower, upper, step, len(words)), Actor(lower, upper, step, len(words))

    def forward(self, past):
        return self.actor(past, self.reader(past), self.reader(past, last=1) if past.n else None)
