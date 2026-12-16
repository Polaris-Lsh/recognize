from __future__ import annotations

import random
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def preprocess(frame: np.ndarray, img_size: int = 64) -> torch.Tensor:
    image = cv2.resize(frame, (img_size, img_size))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(image).permute(2, 0, 1)


def to_image(tensor: torch.Tensor) -> np.ndarray:
    image = tensor.detach().cpu().clamp(-1, 1).permute(1, 2, 0).numpy()
    return cv2.cvtColor(((image + 1) * 127.5).astype(np.uint8), cv2.COLOR_RGB2BGR)


class ActionWorldModel(nn.Module):
    def __init__(self, z_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(24, 48, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(48, 96, 4, 2, 1), nn.ReLU(),
            nn.Flatten(), nn.Linear(96 * 8 * 8, z_dim),
        )
        self.action = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32))
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(z_dim + 32, 256), nn.ReLU(), nn.Linear(256, z_dim))
            for _ in range(2)
        ])
        self.decoder = nn.Sequential(
            nn.Linear(z_dim, 96 * 8 * 8), nn.ReLU(), nn.Unflatten(1, (96, 8, 8)),
            nn.ConvTranspose2d(96, 48, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(48, 24, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(24, 3, 4, 2, 1), nn.Tanh(),
        )
        self.inverse = nn.Sequential(nn.Linear(z_dim * 2, 64), nn.ReLU(), nn.Linear(64, 2))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def next_latents(self, z: torch.Tensor, action: torch.Tensor) -> list[torch.Tensor]:
        za = torch.cat([z, self.action(action / 12.0)], dim=1)
        return [z + head(za) for head in self.heads]

    def decode_next(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.decode(z)

    def forward(self, x: torch.Tensor, action: torch.Tensor, y: torch.Tensor):
        z = self.encode(x)
        target = self.encode(y)
        next_z = self.next_latents(z, action)
        pred_images = [self.decode_next(zn, x) for zn in next_z]
        pred_action = self.inverse(torch.cat([z, target.detach()], dim=1))
        return z, target, next_z, pred_images, self.decode(z), pred_action


class ResidualActionWorldModel(ActionWorldModel):
    def decode_next(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x + self.decode(z), -1, 1)


class OnlineWorld:
    def __init__(self, device: str, seed: int = 42, buffer_size: int = 2048,
                 batch_size: int = 16, updates: int = 4, residual: bool = False):
        self.device = device
        self.rng = random.Random(seed)
        model_class = ResidualActionWorldModel if residual else ActionWorldModel
        self.model = model_class().to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=3e-4)
        self.buffer = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.updates = updates
        self.last_loss = float("nan")
        self.seen = 0

    def _batch(self, items):
        x = torch.stack([item[0] for item in items]).to(self.device)
        action = torch.stack([item[1] for item in items]).to(self.device)
        y = torch.stack([item[2] for item in items]).to(self.device)
        return x, action, y

    @torch.no_grad()
    def predict(self, x: torch.Tensor, action: torch.Tensor):
        self.model.eval()
        xb = x.unsqueeze(0).to(self.device)
        ab = action.unsqueeze(0).to(self.device)
        z = self.model.encode(xb)
        next_z = self.model.next_latents(z, ab)
        images = [self.model.decode_next(zn, xb) for zn in next_z]
        disagreement = F.mse_loss(images[0], images[1]).item()
        return (images[0] + images[1])[0] / 2, disagreement

    @torch.no_grad()
    def choose(self, x: torch.Tensor, candidates: list[tuple[float, float]]) -> tuple[int, list[float]]:
        self.model.eval()
        actions = torch.tensor(candidates, dtype=torch.float32, device=self.device)
        xb = x.unsqueeze(0).to(self.device).expand(len(candidates), -1, -1, -1)
        z = self.model.encode(xb)
        next_z = self.model.next_latents(z, actions)
        images = [self.model.decode_next(zn, xb) for zn in next_z]
        scores = (images[0] - images[1]).square().mean(dim=(1, 2, 3))
        return int(scores.argmax().item()), scores.cpu().tolist()

    def remember(self, x: torch.Tensor, action: torch.Tensor, y: torch.Tensor) -> None:
        self.buffer.append((x.cpu(), action.cpu(), y.cpu()))
        self.seen += 1

    def state(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "buffer": list(self.buffer),
            "world_rng": self.rng.getstate(),
            "seen": self.seen,
        }

    def restore(self, checkpoint: dict) -> None:
        self.model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        if "buffer" in checkpoint:
            restored = [(x.cpu(), action.cpu(), y.cpu()) for x, action, y in checkpoint["buffer"]]
            self.buffer = deque(restored, maxlen=self.buffer.maxlen)
        if "world_rng" in checkpoint:
            self.rng.setstate(checkpoint["world_rng"])
        self.seen = checkpoint.get("seen", len(self.buffer))

    def learn(self) -> float:
        if len(self.buffer) < 4:
            return self.last_loss
        self.model.train()
        losses = []
        for _ in range(self.updates):
            items = self.rng.sample(self.buffer, min(self.batch_size, len(self.buffer)))
            x, action, y = self._batch(items)
            z, target, next_z, pred_images, recon, pred_action = self.model(x, action, y)
            latent = sum(F.mse_loss(zn, target.detach()) for zn in next_z) / 2
            pixel = sum(F.mse_loss(image, y) for image in pred_images) / 2
            reconstruction = F.mse_loss(recon, x)
            inverse = F.mse_loss(pred_action, action / 12.0)
            loss = pixel + 0.5 * reconstruction + 0.2 * latent + 0.1 * inverse
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
            self.optimizer.step()
            losses.append(loss.item())
        self.last_loss = float(np.mean(losses))
        return self.last_loss
