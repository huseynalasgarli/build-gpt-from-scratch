# hw1-build: caspian-7

from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 1024
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


if __name__ == "__main__":

    config = GPTConfig()

    print("Vocabulary size:", config.vocab_size)
    print("Block size:", config.block_size)
    print("Number of layers:", config.n_layer)
    print("Number of heads:", config.n_head)
    print("Embedding dimension:", config.n_embd)
    print("Dropout:", config.dropout)