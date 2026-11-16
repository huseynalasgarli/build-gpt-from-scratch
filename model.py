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


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.config = config

        # Token embeddings
        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.n_embd
        )

        # Positional embeddings
        self.position_embedding = nn.Embedding(
            config.block_size,
            config.n_embd
        )

        # Dropout
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids):

        batch_size, sequence_length = input_ids.shape

        # Token embeddings
        token_vectors = self.token_embedding(input_ids)

        # Position IDs
        positions = torch.arange(
            sequence_length,
            device=input_ids.device
        )

        # Positional embeddings
        position_vectors = self.position_embedding(positions)

        # Combine both embeddings
        x = token_vectors + position_vectors

        x = self.dropout(x)

        return x


if __name__ == "__main__":

    config = GPTConfig()
    model = GPT(config)

    input_ids = torch.tensor([[10, 25, 100, 256]])

    output = model(input_ids)

    print("Input shape:", input_ids.shape)
    print("GPT output shape:", output.shape)