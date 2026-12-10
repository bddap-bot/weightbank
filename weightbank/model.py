from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from typing import Generic, TypeVar

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn

HEADS = 4
CONTEXT = 256
VOCAB = 256
ROUTER_WIDTH = 64
CLASSIC = "classic"
MODERN = "modern"
ARCHITECTURES = (CLASSIC, MODERN)
ROTARY_BASE = 10000.0
SETTLE_PART = 4
FIT_PART = 2
FREED_LEAN = 6.0
HELD_LEAN = 2.0
KEPT_SHARE = 0.6
KEPT_GAIN = 0.1
MAP_LEAD = 2.0


@dataclass(frozen=True)
class Own:
    pass


class Layout(Enum):
    MOD = "mod"
    ENDS = "ends"


@dataclass(frozen=True)
class Drawn:
    draw: int

    def __post_init__(self) -> None:
        if self.draw < 1:
            raise ValueError("a draw is numbered from 1")


@dataclass(frozen=True)
class Fixed:
    chunks: int
    layout: Layout | Drawn = Layout.MOD
    fitted: bool = False
    movable: bool = False

    def map(self, modules: int) -> tuple[int, ...]:
        if self.layout is Layout.MOD:
            return tuple(module % self.chunks for module in range(modules))
        if self.chunks > modules:
            raise ValueError(f"{modules} modules cannot use all of {self.chunks} chunks")
        if self.layout is Layout.ENDS:
            if self.chunks < 3:
                raise ValueError("own ends and a middle need at least 3 chunks")
            middle = self.chunks - 2
            return (0, *(1 + module % middle for module in range(modules - 2)), self.chunks - 1)
        source = random.Random(self.layout.draw)
        while True:
            drawn = tuple(int(source.random() * self.chunks) for _ in range(modules))
            if len(set(drawn)) == self.chunks:
                return drawn


class Settled(Enum):
    NOTHING = "nothing"
    PICKS = "picks"
    ROUTER = "router"


class Lean(Enum):
    NOTHING = "nothing"
    HELD = "held"
    FREED = "freed"
    KEPT = "kept"


@dataclass(frozen=True)
class Routed:
    chunks: int
    noise: bool = True
    keys: bool = False
    settled: Settled = Settled.NOTHING
    lean: Lean = Lean.NOTHING

    def lean_at(self, step: int, steps: int) -> float | None:
        if self.lean is Lean.NOTHING:
            return 0.0
        if self.lean is Lean.KEPT:
            return 0.0
        if self.lean is Lean.HELD:
            return HELD_LEAN
        freed = steps // SETTLE_PART
        if step < freed or not steps:
            return None
        return FREED_LEAN * max(0.0, 1.0 - (step - freed) / max(1, freed))


Sharing = Own | Fixed | Routed


@dataclass(frozen=True)
class ModelConfig:
    modules: int
    width: int
    feed_forward: Sharing = Own()
    attention: Sharing = Own()
    rank: int = 0
    architecture: str = CLASSIC

    def __post_init__(self) -> None:
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"architecture {self.architecture!r} is none of {ARCHITECTURES}")
        if self.rank and isinstance(self.feed_forward, Own) and isinstance(self.attention, Own):
            raise ValueError("a correction needs a shared bank to correct")
        if isinstance(self.feed_forward, Fixed) and self.feed_forward.movable:
            raise ValueError("a movable map is built for the attention bank alone")
        if isinstance(self.attention, Fixed) and self.attention.movable and self.attention.fitted:
            raise ValueError("a movable map goes with no fitted start")


def linear(inputs: int, outputs: int, std: float = 0.02) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    nn.init.normal_(layer.weight, std=std)
    nn.init.zeros_(layer.bias)
    return layer


def residual_std(config: ModelConfig) -> float:
    return 0.02 / math.sqrt(2 * config.modules)


class LowRank(nn.Module):
    def __init__(self, corrected: nn.Linear, rank: int) -> None:
        super().__init__()
        self.read = nn.Parameter(torch.randn(rank, corrected.in_features) * 0.02)
        self.write = nn.Parameter(torch.zeros(corrected.out_features, rank))

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.read.T @ self.write.T


class Correction(nn.Module):
    def __init__(self, first: nn.Linear, second: nn.Linear, rank: int) -> None:
        super().__init__()
        self.first = LowRank(first, rank)
        self.second = LowRank(second, rank)


class RootMeanSquareNorm(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x: Tensor) -> Tensor:
        scale = x.float().square().mean(-1, keepdim=True).add(1e-6).rsqrt()
        return (x.float() * scale * self.weight).to(x.dtype)


def norm(config: ModelConfig) -> nn.Module:
    return RootMeanSquareNorm(config.width) if config.architecture == MODERN else nn.LayerNorm(config.width)


class Chunk(nn.Module):
    def maps(self) -> tuple[nn.Linear, nn.Linear]:
        raise NotImplementedError

    def units(self) -> Tensor:
        raise NotImplementedError

    def reordered(self, order: Tensor) -> dict[str, Tensor]:
        raise NotImplementedError

    def matched(self, reference: Chunk) -> dict[str, Tensor]:
        if self is reference:
            return dict(self.named_parameters())
        _, order = linear_sum_assignment((reference.units() @ self.units().T).detach().float().cpu().numpy(), maximize=True)
        return self.reordered(torch.from_numpy(order).to(self.units().device))


class FeedForward(Chunk):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gated = config.architecture == MODERN
        hidden = 8 * config.width // 3 if self.gated else 4 * config.width
        self.up = linear(config.width, 2 * hidden if self.gated else hidden)
        self.down = linear(hidden, config.width, residual_std(config))

    def maps(self) -> tuple[nn.Linear, nn.Linear]:
        return self.up, self.down

    def units(self) -> Tensor:
        hidden = self.down.in_features
        up = torch.cat([self.up.weight, self.up.bias[:, None]], dim=1).view(-1, hidden, self.up.in_features + 1)
        return torch.cat([*up, self.down.weight.T], dim=1)

    def reordered(self, order: Tensor) -> dict[str, Tensor]:
        rows = torch.cat([order + start for start in range(0, self.up.out_features, self.down.in_features)])
        return {
            "up.weight": self.up.weight[rows],
            "up.bias": self.up.bias[rows],
            "down.weight": self.down.weight[:, order],
            "down.bias": self.down.bias,
        }

    def forward(self, x: Tensor, correction: Correction | None = None) -> Tensor:
        hidden: Tensor = self.up(x)
        if correction is not None:
            hidden = hidden + correction.first(x)
        if self.gated:
            gate, value = hidden.chunk(2, dim=-1)
            hidden = F.silu(gate) * value
        else:
            hidden = F.gelu(hidden)
        out: Tensor = self.down(hidden)
        if correction is not None:
            out = out + correction.second(hidden)
        return out


class AttentionWeights(Chunk):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.qkv = linear(config.width, 3 * config.width)
        self.down = linear(config.width, config.width, residual_std(config))

    def maps(self) -> tuple[nn.Linear, nn.Linear]:
        return self.qkv, self.down

    def units(self) -> Tensor:
        qkv = torch.cat([self.qkv.weight, self.qkv.bias[:, None]], dim=1).view(3, HEADS, -1)
        return torch.cat([*qkv, self.down.weight.T.reshape(HEADS, -1)], dim=1)

    def reordered(self, order: Tensor) -> dict[str, Tensor]:
        width = self.down.in_features
        head = torch.arange(width // HEADS, device=order.device)
        columns = (order[:, None] * len(head) + head).flatten()
        rows = torch.cat([columns + start for start in (0, width, 2 * width)])
        return {
            "qkv.weight": self.qkv.weight[rows],
            "qkv.bias": self.qkv.bias[rows],
            "down.weight": self.down.weight[:, columns],
            "down.bias": self.down.bias,
        }


def rotate(x: Tensor) -> Tensor:
    length, width = x.shape[-2:]
    frequencies = ROTARY_BASE ** (-torch.arange(0, width, 2, device=x.device) / width)
    angles = torch.outer(torch.arange(length, device=x.device), frequencies)
    even, odd = x[..., 0::2], x[..., 1::2]
    turned = torch.stack((even * angles.cos() - odd * angles.sin(), even * angles.sin() + odd * angles.cos()), dim=-1)
    return turned.flatten(-2).to(x.dtype)


def attend(qkv: Tensor, rotary: bool = False) -> Tensor:
    batch, length, _ = qkv.shape
    q, k, v = (part.view(batch, length, HEADS, -1).transpose(1, 2) for part in qkv.chunk(3, dim=-1))
    if rotary:
        q, k = rotate(q), rotate(k)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return out.transpose(1, 2).reshape(batch, length, -1)


@dataclass
class Picks:
    hard: Tensor
    confidence: Tensor
    top: Tensor

    @property
    def chunk(self) -> Tensor:
        return self.hard.argmax(-1)


def pick(logits: Tensor, sample: bool, straight_through: bool) -> Picks:
    confidence = logits.detach().softmax(-1).amax(-1)
    top = logits.argmax(-1)
    if sample:
        return Picks(F.gumbel_softmax(logits, tau=1.0, hard=True), confidence, top)
    hard = F.one_hot(top, logits.shape[-1]).float()
    if straight_through:
        soft = logits.softmax(-1)
        hard = hard - soft.detach() + soft
    return Picks(hard, confidence, top)


class Router(nn.Module):
    def __init__(self, sharing: Routed) -> None:
        super().__init__()
        self.noise = sharing.noise

    def logits(self, x: Tensor, module: int) -> Tensor:
        raise NotImplementedError

    def forward(self, x: Tensor, module: int, home: int = 0, lean: float | Tensor = 0.0) -> Picks:
        logits = self.logits(x, module).float()
        if isinstance(lean, Tensor) or lean:
            logits = logits + lean * F.one_hot(torch.tensor(home, device=x.device), logits.shape[-1])
        return pick(logits, self.training and self.noise, self.training)


class ScoreRouter(Router):
    def __init__(self, config: ModelConfig, sharing: Routed) -> None:
        super().__init__(sharing)
        self.data = linear(config.width, ROUTER_WIDTH)
        self.asker = nn.Parameter(torch.randn(config.modules, ROUTER_WIDTH) * 0.02)
        self.score = linear(ROUTER_WIDTH, sharing.chunks)

    def logits(self, x: Tensor, module: int) -> Tensor:
        logits: Tensor = self.score(torch.tanh(self.data(x) + self.asker[module]))
        return logits


class KeyRouter(Router):
    def __init__(self, config: ModelConfig, sharing: Routed) -> None:
        super().__init__(sharing)
        self.query = linear(config.width, ROUTER_WIDTH)
        self.asker = nn.Parameter(torch.randn(config.modules, config.width) * 0.02)
        self.keys = nn.Parameter(torch.randn(sharing.chunks, ROUTER_WIDTH) * 0.02)

    def logits(self, x: Tensor, module: int) -> Tensor:
        logits: Tensor = self.query(x + self.asker[module]) @ self.keys.T
        return logits


def fixed(like: Tensor, chunk: int, chunks: int) -> Picks:
    hard = torch.zeros(*like.shape[:-1], chunks, device=like.device)
    hard[..., chunk] = 1.0
    return Picks(hard, torch.ones(like.shape[:-1], device=like.device), hard.argmax(-1))


def mix(chunks: Sequence[Callable[[Tensor], Tensor]], picks: Tensor, x: Tensor) -> Tensor:
    out: Tensor | None = None
    for index, chunk in enumerate(chunks):
        pick = picks[..., index : index + 1]
        if not pick.requires_grad and not bool(pick.any()):
            continue
        computed = chunk(x)
        term = pick.to(computed.dtype) * computed
        out = term if out is None else out + term
    assert out is not None
    return out


Stored = TypeVar("Stored", bound=Chunk)


class Bank(nn.Module, Generic[Stored]):
    def __init__(self, config: ModelConfig, sharing: Sharing, chunk: Callable[[ModelConfig], Stored]) -> None:
        super().__init__()
        self.sharing = sharing
        self.unfitted = isinstance(sharing, Fixed) and sharing.fitted
        count = config.modules if isinstance(sharing, Own) or self.unfitted else sharing.chunks
        self.chunks = tuple(chunk(config) for _ in range(count))
        self.registered = nn.ModuleList(self.chunks)
        self.router: Router | None = None
        if isinstance(sharing, Routed):
            self.router = KeyRouter(config, sharing) if sharing.keys else ScoreRouter(config, sharing)
        self.corrections: tuple[Correction, ...] | None = None
        if config.rank and not isinstance(sharing, Own):
            first, second = self.chunks[0].maps()
            self.corrections = tuple(Correction(first, second, config.rank) for _ in range(config.modules))
            self.registered_corrections = nn.ModuleList(self.corrections)
        self.settled_picks: list[int] | None = None
        self.map = sharing.map(config.modules) if isinstance(sharing, Fixed) else None
        self.scores: nn.Parameter | None = None
        self.moves: list[list[int]] = []
        self.start = self.map
        if isinstance(sharing, Fixed) and sharing.movable:
            assert self.map is not None
            # One dimension keeps the scores out of weight decay, which would wear the lead down with no evidence against the map.
            self.scores = nn.Parameter(MAP_LEAD * F.one_hot(torch.tensor(self.map), sharing.chunks).float().flatten())
        self.home = Fixed(sharing.chunks).map(config.modules) if isinstance(sharing, Routed) else ()
        self.lean = sharing.lean_at(0, 0) if isinstance(sharing, Routed) else 0.0
        self.kept: Tensor | None
        keeps = isinstance(sharing, Routed) and sharing.lean is Lean.KEPT
        self.register_buffer("kept", torch.zeros(config.modules) if keeps else None)

    def advance(self, step: int, steps: int) -> None:
        if isinstance(self.sharing, Routed):
            self.lean = self.sharing.lean_at(step, steps)
        if self.unfitted and steps and step >= steps // FIT_PART:
            self.fit()
        if self.scores is not None:
            assert self.map is not None
            leading = tuple(self.scores.view(len(self.map), -1).argmax(-1).tolist())
            self.moves += [[step, module, now] for module, (was, now) in enumerate(zip(self.map, leading)) if was != now]
            self.map = leading

    def leads(self) -> list[float] | None:
        if self.scores is None or self.start is None:
            return None
        scores = self.scores.detach().view(len(self.start), -1)
        home = F.one_hot(torch.tensor(self.start, device=scores.device), scores.shape[1]).bool()
        own = scores[home]
        return (own - scores.masked_fill(home, -math.inf).amax(-1)).tolist() if scores.shape[1] > 1 else own.tolist()

    def other_chunks(self, module: int) -> dict[str, Tensor] | None:
        if self.scores is None or not self.scores.requires_grad or not torch.is_grad_enabled():
            return None
        assert self.map is not None
        share = self.scores.view(len(self.map), -1)[module].softmax(-1)
        stored = [dict(chunk.named_parameters()) for chunk in self.chunks]
        mixed = {
            name: torch.stack([chunk[name].detach() for chunk in stored]).mul(share.view(-1, *[1] * weight.dim())).sum(0)
            for name, weight in stored[0].items()
        }
        # Weights of exactly zero: they change no output and no chunk's gradient, and carry to the scores what each chunk's share would do.
        return {name: weight - weight.detach() for name, weight in mixed.items()}

    def spare_weights(self) -> int:
        if self.scores is not None:
            return self.scores.numel()
        if not self.unfitted or isinstance(self.sharing, Own):
            return 0
        return sum(parameter.numel() for chunk in self.chunks[self.sharing.chunks :] for parameter in chunk.parameters())

    @torch.no_grad()
    def fit(self) -> None:
        assert isinstance(self.sharing, Fixed) and self.map is not None
        kept = self.chunks[: self.sharing.chunks]
        means = []
        for index, stored in enumerate(kept):
            members = [own for own, chunk in zip(self.chunks, self.map) if chunk == index]
            matched = [member.matched(members[0]) for member in members]
            means.append({name: torch.stack([member[name] for member in matched]).mean(0) for name in matched[0]})
        for stored, mean in zip(kept, means):
            for name, parameter in stored.named_parameters():
                parameter.copy_(mean[name])
        self.chunks = kept
        self.registered = nn.ModuleList(kept)
        self.unfitted = False

    def correction(self, module: int) -> Correction | None:
        return None if self.corrections is None else self.corrections[module]

    def settles(self) -> bool:
        return isinstance(self.sharing, Routed) and self.sharing.settled is not Settled.NOTHING

    def settle(self, common: list[int]) -> None:
        assert isinstance(self.sharing, Routed) and self.router is not None
        if self.sharing.settled is Settled.PICKS:
            self.settled_picks = common
        elif self.sharing.settled is Settled.ROUTER:
            self.router.requires_grad_(False)

    def keep(self, module: int, top: Tensor) -> None:
        if self.kept is not None:
            short = KEPT_SHARE - (top == self.home[module]).float().mean()
            self.kept[module] = (self.kept[module] + KEPT_GAIN * short).clamp(min=0.0)

    def picks(self, x: Tensor, module: int) -> Picks | None:
        if self.settled_picks is not None:
            return fixed(x, self.settled_picks[module], len(self.chunks))
        if self.router is not None:
            if self.lean is None:
                return fixed(x, self.home[module], len(self.chunks))
            home = self.home[module]
            picks: Picks = self.router(x, module, home, self.lean if self.kept is None else self.kept[module].clone())
            if self.training and torch.is_grad_enabled():
                self.keep(module, picks.top)
            return picks
        if self.map is not None and not self.unfitted:
            return fixed(x, self.map[module], len(self.chunks))
        return None


@dataclass
class Trace:
    feed_forward: list[Picks] = field(default_factory=list)
    attention: list[Picks] = field(default_factory=list)


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token = nn.Embedding(VOCAB, config.width)
        self.rotary = config.architecture == MODERN
        self.position = None if self.rotary else nn.Embedding(CONTEXT, config.width)
        for embedding in (self.token, self.position):
            if embedding is not None:
                nn.init.normal_(embedding.weight, std=0.02)
        self.attention_norm = nn.ModuleList(norm(config) for _ in range(config.modules))
        self.feed_forward_norm = nn.ModuleList(norm(config) for _ in range(config.modules))
        self.attention = Bank(config, config.attention, AttentionWeights)
        self.feed_forward = Bank(config, config.feed_forward, FeedForward)
        self.final_norm = norm(config)
        self.head = linear(config.width, VOCAB)

    def advance(self, step: int, steps: int) -> None:
        for bank in (self.attention, self.feed_forward):
            bank.advance(step, steps)

    def unfitted(self) -> bool:
        return self.attention.unfitted or self.feed_forward.unfitted

    def clipped(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter is not self.attention.scores]

    def stored_weights(self) -> int:
        spare = self.attention.spare_weights() + self.feed_forward.spare_weights()
        return sum(parameter.numel() for parameter in self.parameters()) - spare

    def _attention(self, x: Tensor, module: int, trace: list[Picks]) -> Tensor:
        bank = self.attention
        picks = bank.picks(x, module)
        if picks is None:
            own = bank.chunks[module]
            out: Tensor = own.down(attend(own.qkv(x), self.rotary))
            return out
        trace.append(picks)
        correction = bank.correction(module)
        others = bank.other_chunks(module)
        qkv = mix([chunk.qkv for chunk in bank.chunks], picks.hard, x)
        if correction is not None:
            qkv = qkv + correction.first(x)
        if others is not None:
            qkv = qkv + F.linear(x.detach(), others["qkv.weight"], others["qkv.bias"])
        attended = attend(qkv, self.rotary)
        out = mix([chunk.down for chunk in bank.chunks], picks.hard, attended)
        if correction is not None:
            out = out + correction.second(attended)
        if others is not None:
            out = out + F.linear(attended.detach(), others["down.weight"], others["down.bias"])
        return out

    def _feed_forward(self, x: Tensor, module: int, trace: list[Picks]) -> Tensor:
        bank = self.feed_forward
        picks = bank.picks(x, module)
        if picks is None:
            out: Tensor = bank.chunks[module](x)
            return out
        trace.append(picks)
        correction = bank.correction(module)
        return mix([partial(chunk, correction=correction) for chunk in bank.chunks], picks.hard, x)

    def forward(self, tokens: Tensor) -> tuple[Tensor, Trace]:
        trace = Trace()
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x: Tensor = self.token(tokens)
        if self.position is not None:
            x = x + self.position(positions)
        for module in range(self.config.modules):
            x = x + self._attention(self.attention_norm[module](x), module, trace.attention)
            x = x + self._feed_forward(self.feed_forward_norm[module](x), module, trace.feed_forward)
        logits: Tensor = self.head(self.final_norm(x))
        return logits, trace
