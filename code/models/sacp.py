"""Slot Attention Action-Conditioned Predictor (SACP).

Multi-task learning: next-frame prediction + scene reconstruction + action prediction.
Simplified version for quick validation; optimizations defer to later iterations.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import NamedTuple


class SACPOutput(NamedTuple):
    x_pred: torch.Tensor      # (B, 3, 64, 64) next frame prediction
    x_recon: torch.Tensor     # (B, 3, 64, 64) current frame reconstruction
    a_pred: torch.Tensor      # (B, 2) action prediction [dpan, dtilt]
    masks: torch.Tensor       # (B, 4, 64, 64) soft attention masks
    z: torch.Tensor           # (B, 256) encoder latent


class SACP(nn.Module):
    """Simplified Slot Attention Action-Conditioned Predictor."""

    def __init__(self, img_size: int = 64, num_slots: int = 4, z_dim: int = 256):
        super().__init__()
        self.img_size = img_size
        self.num_slots = num_slots
        self.z_dim = z_dim

        # Encoder: RGB → latent
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(),
        )  # 64×64 → 8×8, 128 channels

        self.encoder_to_z = nn.Linear(128 * 8 * 8, z_dim)

        # Slot decomposition (simple: spatial average pooling + linear)
        self.to_slots = nn.Linear(z_dim, num_slots * 32)

        # Action embedding
        self.action_embed = nn.Sequential(
            nn.Linear(2, 32), nn.ReLU(),
            nn.Linear(32, 32)
        )

        # Decoder: z + action → next frame
        self.decoder_pred = nn.Sequential(
            nn.Linear(z_dim + 32, z_dim), nn.ReLU(),
            nn.Linear(z_dim, 128 * 8 * 8), nn.ReLU(),
            nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Tanh(),
        )

        # Decoder: z → current frame reconstruction
        self.decoder_recon = nn.Sequential(
            nn.Linear(z_dim, z_dim), nn.ReLU(),
            nn.Linear(z_dim, 128 * 8 * 8), nn.ReLU(),
            nn.Unflatten(1, (128, 8, 8)),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Tanh(),
        )

        # Action prediction head (from slots)
        self.action_head = nn.Sequential(
            nn.Linear(num_slots * 32, 64), nn.ReLU(),
            nn.Linear(64, 2)
        )

        # Mask generation: simple learned masks per slot
        self.mask_gen = nn.Sequential(
            nn.Linear(z_dim, 256), nn.ReLU(),
            nn.Linear(256, num_slots * (img_size * img_size))
        )

    def forward(self, x: torch.Tensor, action: torch.Tensor) -> SACPOutput:
        """
        Args:
            x: (B, 3, 64, 64) current frame
            action: (B, 2) [dpan, dtilt]

        Returns:
            SACPOutput
        """
        B = x.shape[0]
        device = x.device

        # Encode
        feat = self.encoder(x)  # (B, 128, 8, 8)
        z = self.encoder_to_z(feat.reshape(B, -1))  # (B, z_dim)

        # Decompose into slots
        slots = self.to_slots(z).reshape(B, self.num_slots, 32)  # (B, num_slots, 32)

        # Action embedding
        a_emb = self.action_embed(action)  # (B, 32)

        # Action prediction directly from slots
        slots_flat = slots.reshape(B, -1)
        a_pred = self.action_head(slots_flat)  # (B, 2)

        # Next frame prediction: condition on action
        z_action = torch.cat([z, a_emb], dim=1)  # (B, z_dim + 32)
        x_pred = self.decoder_pred(z_action)  # (B, 3, 64, 64)

        # Current frame reconstruction (only z, no action)
        x_recon = self.decoder_recon(z)  # (B, 3, 64, 64)

        # Generate masks
        mask_logits = self.mask_gen(z)  # (B, num_slots * img_size²)
        masks = mask_logits.reshape(B, self.num_slots, self.img_size, self.img_size)
        masks = F.softmax(masks.reshape(B, self.num_slots, -1), dim=1).reshape(B, self.num_slots, self.img_size, self.img_size)

        return SACPOutput(
            x_pred=x_pred,
            x_recon=x_recon,
            a_pred=a_pred,
            masks=masks,
            z=z
        )
