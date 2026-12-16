"""Structure32 harness functions used by this experiment."""
import torch
OBJECTIVE = "semantic_sign_v1"


def image_bits(r):
    if not torch.isfinite(r).all():
        raise ValueError('Nonfinite semantic coordinates')
    return torch.where(r >= 0, torch.ones_like(r), -torch.ones_like(r))
