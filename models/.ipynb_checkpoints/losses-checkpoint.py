import torch
import torch.nn.functional as F


def reconstruction_loss(original, reconstructed):

    mse = F.mse_loss(original, reconstructed)

    cosine = 1 - F.cosine_similarity(
        original,
        reconstructed,
        dim=-1
    ).mean()

    return mse + cosine