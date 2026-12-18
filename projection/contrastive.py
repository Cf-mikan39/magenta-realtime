"""Split-local observed positives and one-way, unique-audio multi-positive loss.

No encoder, optimizer, random sampling or media access. Query rows retain the
original pair weighting. Positive audio keys are uniformly weighted; gallery
duplicates are removed before the denominator. A row with no negatives is zero.
"""
from collections import defaultdict
import math

import torch
from torch.nn import functional as F


class KnownPairs:
  def __init__(self, rows, split):
    if split not in ("train", "val") or not rows or any(r["split"] != split for r in rows):
      raise ValueError("Contrastive positives require one nonempty Train/Val split; Test is forbidden")
    self.split = split
    self.images = [r["image_key"] for r in rows]
    self.audio = [r["audio_key"] for r in rows]
    self.positives = defaultdict(set)
    for image, audio in zip(self.images, self.audio):
      self.positives[image].add(audio)

  @classmethod
  def from_caches(cls, image, audio, split):
    return cls([{"split": p.split, "image_key": image.manifest["refs"][p.pair_id]["key"],
                 "audio_key": audio.target_key(p.pair_id)}
                for p in image.pairs if p.split == split], split)

  def batch(self, indices):
    indices = [int(i) for i in indices]
    if not indices or any(i < 0 or i >= len(self.images) for i in indices):
      raise ValueError("Invalid split-local pair indices")
    first, keys = [], []
    seen = set()
    for j, i in enumerate(indices):
      key = self.audio[i]
      if key not in seen:
        seen.add(key); first.append(j); keys.append(key)
    mask = [[key in self.positives[self.images[i]] for key in keys] for i in indices]
    return first, mask

  def summary(self):
    return {"split": self.split, "pairs": len(self.images),
            "unique_images": len(set(self.images)), "unique_audio_targets": len(set(self.audio)),
            "images_with_multiple_targets": sum(len(v) > 1 for v in self.positives.values()),
            "positive_edges": sum(len(v) for v in self.positives.values()),
            "definition": "direct observed image-content-key to audio-target-key edges in this split only"}


def multi_positive_loss(predicted, teachers, first, positive_mask, temperature=.07):
  """Per-query mean negative log probability over known positive unique targets.

  L_i = logsumexp_j(s_ij/tau) - mean_{p in P_i}(s_ip/tau).
  Rows with no negative targets contribute exactly zero to the pair mean.
  """
  if not math.isfinite(temperature) or temperature <= 0:
    raise ValueError("temperature must be finite and positive")
  if predicted.ndim != 2 or teachers.shape != predicted.shape or len(predicted) == 0:
    raise ValueError("Nonempty matching prediction/teacher matrices required")
  if not first or len(set(first)) != len(first) or any(j < 0 or j >= len(teachers) for j in first):
    raise ValueError("Invalid unique-gallery indices")
  mask = torch.as_tensor(positive_mask, dtype=torch.bool, device=predicted.device)
  if mask.shape != (len(predicted), len(first)) or not mask.any(dim=1).all():
    raise ValueError("Each query requires at least one observed positive")
  query = F.normalize(predicted, dim=-1, eps=1e-8)
  gallery = F.normalize(teachers.detach()[first], dim=-1, eps=1e-8)
  similarity = query @ gallery.T
  logits = similarity / temperature
  active = (~mask).any(dim=1)
  loss = -(F.log_softmax(logits, dim=1) * mask).sum(dim=1) / mask.sum(dim=1)
  loss = torch.where(active, loss, torch.zeros_like(loss))
  with torch.no_grad():
    order = torch.argsort(logits, dim=1, descending=True, stable=True)
    top = torch.gather(mask, 1, order)
    diagnostics = {"batch_recall_at_1": top[:, :1].any(dim=1).float().mean().item(),
                   "batch_recall_at_5": top[:, :5].any(dim=1).float().mean().item(),
                   "batch_gallery_size": float(len(first)),
                   "no_negative_fraction": (~active).float().mean().item()}
  return loss, diagnostics


def parameter_gradient_norms(components, parameters, weights):
  """Read gradients without populating .grad, stepping, or consuming RNG."""
  parameters = list(parameters)
  result = {}
  for name, component in components.items():
    gradients = torch.autograd.grad(component.mean(), parameters, retain_graph=True,
                                    allow_unused=True)
    squared = sum(g.detach().double().square().sum().item() for g in gradients if g is not None)
    result["gradient_" + name + "_raw"] = math.sqrt(squared)
    result["gradient_" + name + "_weighted"] = math.sqrt(squared) * weights[name]
  denominator = sum(result["gradient_" + name + "_weighted"] for name in components)
  for name in components:
    result["gradient_" + name + "_relative"] = (result["gradient_" + name + "_weighted"] / denominator
                                               if denominator else 0.)
  return result
