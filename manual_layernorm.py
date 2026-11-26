import torch
import torch.nn as nn


class ManualLayerNorm(nn.Module):

    def __init__(self, n_embd, eps=1e-5):
        super().__init__()

        self.eps = eps

        # Learnable parameters
        self.gamma = nn.Parameter(torch.ones(n_embd))
        self.beta = nn.Parameter(torch.zeros(n_embd))
    def forward(self, x):

        # Calculate mean
        mean = x.mean(dim=-1, keepdim=True)

        # Calculate variance
        variance = x.var(
            dim=-1,
            keepdim=True,
            unbiased=False
        )

        # Normalize
        x_normalized = (
            (x - mean) /
            torch.sqrt(variance + self.eps)
        )

        # Scale and shift
        output = self.gamma * x_normalized + self.beta

        return output

# Create input
x = torch.tensor([
    [10., 20., 30., 40.],
    [100., 200., 300., 400.]
])

# Initialize both implementations
manual_ln = ManualLayerNorm(4)
pytorch_ln = nn.LayerNorm(4)

# Compare outputs
manual_output = manual_ln(x)
pytorch_output = pytorch_ln(x)

print("Manual LayerNorm:")
print(manual_output)

print("\nPyTorch LayerNorm:")
print(pytorch_output)

print("\nMaximum difference:")
print((manual_output - pytorch_output).abs().max().item())

print("\nOutputs identical:")
print(torch.allclose(manual_output, pytorch_output))

print("\nLearnable parameters:")

for name, param in manual_ln.named_parameters():
    print(name, param)
    print("Requires gradient:", param.requires_grad)