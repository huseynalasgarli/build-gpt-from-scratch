import torch
import numpy as np
import pandas as pd
import matplotlib

print("PyTorch:", torch.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)

print("CUDA available:", torch.cuda.is_available())
print("Environment is ready!")