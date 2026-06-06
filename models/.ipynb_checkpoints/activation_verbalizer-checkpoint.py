import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration

from models.projector import ActivationProjector

class ActivationVerbalizer(nn.Module):

    def __init__(self, hidden_dim=2048, projection_dim=768):

        super().__init__()

        self.projector = ActivationProjector(
            hidden_dim,
            projection_dim
        )

        self.language_model = T5ForConditionalGeneration.from_pretrained(
            "google/flan-t5-base"
        )

    def forward(self, activation):

        projected = self.projector(activation)

        return projected