EXPERIMENTS = {
    "S": {
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 64,
    },
    "M": {
        "n_layer": 4,
        "n_head": 4,
        "n_embd": 128,
    },
    "L": {
        "n_layer": 6,
        "n_head": 6,
        "n_embd": 192,
    },
    "A1": {
        "use_position_embedding": False,
    },
    "A2": {
        "pre_layer_norm": False,
    },
    "A3": {
        "max_lr": 1e-2,
    },
    "A4": {
        "dropout": 0.2,
    },
    "A5": {
        "block_size": 256,
    },
}
