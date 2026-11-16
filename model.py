# hw1-build: caspian-7

from dataclasses import dataclass
import torch
import torch.nn as nn

@dataclass
class GPTConfig:
    vocab_size: int = 1024
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                config.n_embd,
                4 * config.n_embd,
                bias=False
            ),
            nn.GELU(approximate="tanh"),
            nn.Linear(
                4 * config.n_embd,
                config.n_embd,
                bias=False
            ),
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.network(x)

class TransformerBlock(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attention = CausalSelfAttentionK(config)

        self.ln2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):

        # Attention with residual connection
        x = x + self.attention(self.ln1(x))

        # MLP with residual connection
        x = x + self.mlp(self.ln2(x))

        return x

class CausalSelfAttentionK(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.n_head = config.n_head
        self.n_embd = config.n_embd

        # Dimension of each attention head
        self.head_dim = config.n_embd // config.n_head

        # Generate Query, Key and Value together
        self.qkv = nn.Linear(
            config.n_embd,
            3 * config.n_embd,
            bias=False
        )

        # Output projection
        self.proj = nn.Linear(
            config.n_embd,
            config.n_embd,
            bias=False
        )

        # Attention dropout
        self.attn_dropout = nn.Dropout(config.dropout)

        # Causal mask
        mask = torch.tril(
            torch.ones(config.block_size, config.block_size)
        )

        self.register_buffer("mask", mask.view(
            1, 1, config.block_size, config.block_size
        ))

    def forward(self, x):

        B, T, C = x.shape

        # Calculate Q, K and V
        qkv = self.qkv(x)

        # Split into three tensors
        q, k, v = qkv.chunk(3, dim=-1)

        # Split into multiple heads
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Calculate attention scores
        scores = q @ k.transpose(-2, -1)

        scores = scores / (self.head_dim ** 0.5)

        # Apply causal mask
        scores = scores.masked_fill(
            self.mask[:, :, :T, :T] == 0,
            float("-inf")
        )

        # Convert scores into probabilities
        weights = torch.softmax(scores, dim=-1)

        weights = self.attn_dropout(weights)

        # Apply attention to values
        output = weights @ v

        # Combine attention heads
        output = output.transpose(1, 2).contiguous()
        output = output.view(B, T, C)

        # Final projection
        output = self.proj(output)

        return output


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size, config.n_embd
        )

        self.position_embedding = nn.Embedding(
            config.block_size, config.n_embd
        )

        self.dropout = nn.Dropout(config.dropout)

        self.blocks = nn.Sequential(
            *[TransformerBlock(config) for _ in range(config.n_layer)]
        )

        self.ln_f = nn.LayerNorm(config.n_embd)

        self.lm_head = nn.Linear(
            config.n_embd,
            config.vocab_size,
            bias=False
        )

        # Tie input and output embeddings
        self.lm_head.weight = self.token_embedding.weight

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape

        token_vectors = self.token_embedding(idx)

        positions = torch.arange(
            T, device=idx.device
        )

        position_vectors = self.position_embedding(positions)

        x = token_vectors + position_vectors
        x = self.dropout(x)

        x = self.blocks(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            B, T, C = logits.shape

            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss_function = nn.CrossEntropyLoss()

            loss = loss_function(logits, targets)

        return logits, loss

if __name__ == "__main__":

    config = GPTConfig()
    model = GPT(config)

    input_ids = torch.tensor([[10, 25, 100, 256]])

    output = model(input_ids)

    print("Input shape:", input_ids.shape)
    print("GPT output shape:", output.shape)