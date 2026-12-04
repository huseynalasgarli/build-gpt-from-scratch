import json

for name in ["s_model", "m_model", "l_model"]:
    path = f"logs/{name}_config.json"

    with open(path, "r") as f:
        config = json.load(f)

    print(f"\n{name}:")
    print(config)