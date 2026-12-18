import os
import numpy as np
import torch

class EMA:

    def __init__(self, model, decay: float, ramp: bool=False):
        self.decay, self.ramp = (decay, ramp)
        sd = model.state_dict()
        self.shadow = {k: v.detach().clone().float() for k, v in sd.items() if v.is_floating_point()}
        self.other = {k: v.detach().clone() for k, v in sd.items() if not v.is_floating_point()}
        self.keys = list(self.shadow)
        self.live = [sd[k] for k in self.keys]

    @torch.no_grad()
    def update(self, step: int=0):
        d = min(self.decay, (1 + step) / (10 + step)) if self.ramp else self.decay
        torch._foreach_lerp_([self.shadow[k] for k in self.keys], self.live, 1 - d)

    def state_dict(self):
        return {**self.shadow, **self.other}

def lr_lambda(step: int, warmup: int) -> float:
    return min(1.0, (step + 1) / max(1, warmup))

def reseed(seed: int, rank: int, step: int):
    torch.manual_seed(int(np.random.SeedSequence([seed, rank, step]).generate_state(1)[0]))

def save_atomic(obj, path: str):
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)
