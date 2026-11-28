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

    use_position_embedding: bool = True
    pre_layer_norm: bool = True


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
        self.config = config

        # First normalization
        self.ln1 = nn.LayerNorm(config.n_embd)

        # Self-attention
        self.attention = CausalSelfAttentionK(config)

        # Second normalization
        self.ln2 = nn.LayerNorm(config.n_embd)

        # Feed-forward network
        self.mlp = MLP(config)

    def forward(
        self,
        x,
        past_kv=None,
        use_cache=False,
        return_attention=False
    ):
        if self.config.pre_layer_norm:
            # Pre-LN
            if return_attention:
                attention_output, present_kv, attention_weights = self.attention(
                    self.ln1(x),
                    past_kv=past_kv,
                    use_cache=use_cache,
                    return_attention=True
                )
            else:
                attention_output, present_kv = self.attention(
                    self.ln1(x),
                    past_kv=past_kv,
                    use_cache=use_cache
                )

            x = x + attention_output
            x = x + self.mlp(self.ln2(x))

        else:
            # Post-LN
            if return_attention:
                attention_output, present_kv, attention_weights = self.attention(
                    x,
                    past_kv=past_kv,
                    use_cache=use_cache,
                    return_attention=True
                )
            else:
                attention_output, present_kv = self.attention(
                    x,
                    past_kv=past_kv,
                    use_cache=use_cache
                )

            x = self.ln1(x + attention_output)
            x = self.ln2(x + self.mlp(x))

        if return_attention:
            return x, present_kv, attention_weights

        return x, present_kv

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

    def forward(
            self,
            x,
            past_kv=None,
            use_cache=False,
            return_attention=False
    ):
        B, T, C = x.shape

        # Calculate Q, K and V
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Split into attention heads
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Reuse previous keys and values
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)
            v = torch.cat((past_v, v), dim=2)

        # Save current keys and values
        present_kv = (k, v) if use_cache else None

        # Calculate attention scores
        scores = q @ k.transpose(-2, -1)
        scores = scores / (self.head_dim ** 0.5)

        # Apply causal mask
        past_length = k.size(2) - T

        mask = self.mask[
            :,
            :,
            past_length:past_length + T,
            :past_length + T
        ]

        scores = scores.masked_fill(
            mask == 0,
            float("-inf")
        )

        # Calculate attention probabilities
        weights = torch.softmax(scores, dim=-1)

        # Preserve weights for visualization
        attention_weights = weights if return_attention else None

        # Apply dropout for attention computation
        weights = self.attn_dropout(weights)

        # Apply attention to values
        output = weights @ v

        # Combine attention heads
        output = output.transpose(1, 2).contiguous()
        output = output.view(B, T, C)

        # Final projection
        output = self.proj(output)

        if return_attention:
            return output, present_kv, attention_weights

        return output, present_kv


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config

        self.token_embedding = nn.Embedding(
            config.vocab_size, config.n_embd
        )

        if config.use_position_embedding:
            self.position_embedding = nn.Embedding(
                config.block_size,
                config.n_embd
            )
        else:
            self.position_embedding = None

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

    def forward(
            self,
            idx,
            targets=None,
            past_kvs=None,
            use_cache=False,
            return_attention=False
    ):
        B, T = idx.shape

        # Determine past sequence length
        past_length = 0

        if past_kvs is not None:
            past_length = past_kvs[0][0].size(2)

        if past_length + T > self.config.block_size:
            raise ValueError("Sequence length exceeds block_size")
        # Token embeddings
        token_vectors = self.token_embedding(idx)

        # Position embeddings
        token_vectors = self.token_embedding(idx)

        if self.position_embedding is not None:
            positions = torch.arange(
                past_length,
                past_length + T,
                device=idx.device
            )

            position_vectors = self.position_embedding(positions)
            x = token_vectors + position_vectors
        else:
            x = token_vectors

        x = self.dropout(x)

        # Transformer blocks
        presents = []
        all_attention_weights = []

        for i, block in enumerate(self.blocks):

            past_kv = None if past_kvs is None else past_kvs[i]

            if return_attention:
                x, present_kv, weights = block(
                    x,
                    past_kv=past_kv,
                    use_cache=use_cache,
                    return_attention=True
                )

                all_attention_weights.append(weights)

            else:
                x, present_kv = block(
                    x,
                    past_kv=past_kv,
                    use_cache=use_cache
                )

            if use_cache:
                presents.append(present_kv)

        # Final normalization
        x = self.ln_f(x)

        # Language model head
        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            B, T, C = logits.shape

            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss_function = nn.CrossEntropyLoss()
            loss = loss_function(logits, targets)

        if use_cache and return_attention:
            return logits, loss, presents, all_attention_weights

        if use_cache:
            return logits, loss, presents

        if return_attention:
            return logits, loss, all_attention_weights

        return logits, loss



if __name__ == "__main__":

    config = GPTConfig()
    model = GPT(config)

    input_ids = torch.tensor([[10, 25, 100, 256]])

    logits, loss = model(input_ids)

    print("Input shape:", input_ids.shape)
    print("GPT output shape:", logits.shape)

