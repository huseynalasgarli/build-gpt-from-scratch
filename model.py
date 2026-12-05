from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 1024
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    use_position_embedding: bool = True
    pre_layer_norm: bool = True


class CausalSelfAttentionK(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head

        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.attn_dropout = nn.Dropout(config.dropout)

        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer(
            "mask", mask.view(1, 1, config.block_size, config.block_size)
        )

    def forward(self, x, past_kv=None, use_cache=False):
        B, T, C = x.shape

        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present_kv = (k, v) if use_cache else None

        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        past_length = k.size(2) - T
        mask = self.mask[:, :, past_length:past_length + T, :past_length + T]
        scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        out = weights @ v                                   # [B, H, T, head_dim]
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out), present_kv


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = F.gelu(self.fc(x), approximate="tanh")
        return self.dropout(self.proj(x))


class Block(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.pre_layer_norm = config.pre_layer_norm
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttentionK(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, past_kv=None, use_cache=False):
        if self.pre_layer_norm:
            attn_out, present_kv = self.attn(self.ln1(x), past_kv, use_cache)
            x = x + attn_out
            x = x + self.mlp(self.ln2(x))
        else:
            attn_out, present_kv = self.attn(x, past_kv, use_cache)
            x = self.ln1(x + attn_out)
            x = self.ln2(x + self.mlp(x))
        return x, present_kv


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        if config.use_position_embedding:
            self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        else:
            self.position_embedding = None
        self.dropout = nn.Dropout(config.dropout)

        self.blocks = []
        for i in range(config.n_layer):
            block = Block(config)
            self.add_module(f"block_{i}", block)
            self.blocks.append(block)

        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight      # weight tying

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, past_kvs=None, use_cache=False):

        B, T = idx.shape
        past_length = 0 if past_kvs is None else past_kvs[0][0].size(2)
        if past_length + T > self.config.block_size:
            raise ValueError("sequence length exceeds block_size")

        x = self.token_embedding(idx)
        if self.position_embedding is not None:
            positions = torch.arange(past_length, past_length + T, device=idx.device)
            x = x + self.position_embedding(positions)
        x = self.dropout(x)

        presents = []
        for i, block in enumerate(self.blocks):
            past_kv = None if past_kvs is None else past_kvs[i]
            x, present_kv = block(x, past_kv, use_cache)
            presents.append(present_kv)

        x = self.ln_f(x)
        logits = self.lm_head(x)                                # [B, T, V]

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(B * T, -1), targets.reshape(B * T)
            )

        if use_cache:
            return logits, loss, presents
        return logits, loss