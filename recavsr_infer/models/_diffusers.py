# Added in this fork (2027-01-01). From diffusers 0.43.0: models/activations.py, attention.py,
# embeddings.py and normalization.py. Copyright 2025 The HuggingFace Team, licensed under
# the Apache License, Version 2.0 (see LICENSE).
"""What the DiT uses of diffusers, which takes 2 seconds to import: the same names and values,
without the choices that the DiT does not make."""

import functools
import inspect
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


class ConfigMixin:
    @classmethod
    def from_config(cls, config):
        return cls(**config)


def register_to_config(init):
    """The arguments of ``__init__`` stay in ``self.config``."""

    @functools.wraps(init)
    def initialize(self, *args, **options):
        given = inspect.signature(init).bind(self, *args, **options)
        given.apply_defaults()
        init(self, *args, **options)
        self.config = SimpleNamespace(**dict(list(given.arguments.items())[1:]))

    return initialize


class FP32LayerNorm(nn.LayerNorm):
    def forward(self, inputs):
        weight, bias = (None if x is None else x.float() for x in (self.weight, self.bias))
        normed = F.layer_norm(inputs.float(), self.normalized_shape, weight, bias, self.eps)
        return normed.to(inputs.dtype)


class GELU(nn.Module):
    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj, self.approximate = nn.Linear(dim_in, dim_out), "tanh"

    def forward(self, hidden_states):
        return F.gelu(self.proj(hidden_states), approximate=self.approximate)


class FeedForward(nn.Module):
    def __init__(self, dim, inner_dim):
        super().__init__()
        self.net = nn.ModuleList(
            [GELU(dim, inner_dim), nn.Dropout(0.0), nn.Linear(inner_dim, dim)]
        )

    def forward(self, hidden_states):
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states


class PixArtAlphaTextProjection(nn.Module):
    def __init__(self, in_features, hidden_size):
        super().__init__()
        self.linear_1 = nn.Linear(in_features, hidden_size)
        self.act_1 = nn.GELU(approximate="tanh")
        self.linear_2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, caption):
        return self.linear_2(self.act_1(self.linear_1(caption)))


class TimestepEmbedding(nn.Module):
    def __init__(self, in_channels, time_embed_dim):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, time_embed_dim)

    def forward(self, sample):
        return self.linear_2(self.act(self.linear_1(sample)))


class Timesteps(nn.Module):
    """[N] -> their cosines and sines [N, num_channels]."""

    def __init__(self, num_channels):
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps):
        half = self.num_channels // 2
        place = torch.arange(half, dtype=torch.float32, device=timesteps.device)
        angles = timesteps[:, None].float() * torch.exp(-math.log(10000) * place / half)[None]
        return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1)


def get_1d_rotary_pos_embed(dim, size, theta, dtype=torch.float64):
    """(cosines, sines) [size, dim] in FP32, each twice in a row."""
    frequencies = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=dtype) / dim))
    angles = torch.outer(torch.arange(size), frequencies)
    return tuple(x.repeat_interleave(2, dim=1).float() for x in (angles.cos(), angles.sin()))
