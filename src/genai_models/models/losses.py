import torch
import torch.nn.functional as F

def class_balance_weights(label: torch.Tensor, num_classes: int, eps: float=1e-06, cap: float=200.0):
    with torch.no_grad():
        counts = torch.bincount(label.reshape(-1), minlength=num_classes).float()
        w = (counts.sum() / (num_classes * (counts + eps))).clamp(max=cap)
        return torch.where(counts > 0, w, torch.zeros_like(w))

def _wce(logits, target, class_w, wmap=None):
    logp = F.log_softmax(logits.float(), 1).gather(1, target[:, None])[:, 0]
    w = class_w[target]
    l = -w * logp
    wm = w if wmap is None else w * wmap
    if wmap is not None:
        l = l * wmap
    return l.sum() / wm.sum().clamp(min=1e-06)

def oasis_d_loss(logits_real, logits_fake, label, num_classes: int, wmap=None):
    w = class_balance_weights(label, num_classes)
    w_full = torch.cat([w, torch.ones(1, device=w.device)])
    fake_tgt = torch.full_like(label, num_classes)
    return _wce(logits_real, label, w_full, wmap) + _wce(logits_fake, fake_tgt, w_full, wmap)

def oasis_g_loss(logits_fake, label, num_classes: int, wmap=None):
    w = class_balance_weights(label, num_classes)
    w_full = torch.cat([w, torch.zeros(1, device=w.device)])
    return _wce(logits_fake, label, w_full, wmap)

def labelmix(label, real, fake):
    classes = label.unique()
    keep = classes[torch.rand(classes.shape, device=label.device) < 0.5]
    mask = torch.isin(label, keep).unsqueeze(1).to(real.dtype)
    return (mask, mask * real + (1 - mask) * fake)

def _rand_translation(x, ratio=0.125, p=1.0):
    b, _, h, w = x.shape
    sh, sw = (int(h * ratio + 0.5), int(w * ratio + 0.5))
    ty = torch.randint(-sh, sh + 1, [b, 1, 1], device=x.device)
    tx = torch.randint(-sw, sw + 1, [b, 1, 1], device=x.device)
    if p < 1.0:
        keep = (torch.rand(b, 1, 1, device=x.device) < p).long()
        ty, tx = (ty * keep, tx * keep)
    gb, gy, gx = torch.meshgrid(torch.arange(b, device=x.device), torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing='ij')
    gy = torch.clamp(gy + ty + 1, 0, h + 1)
    gx = torch.clamp(gx + tx + 1, 0, w + 1)
    xp = F.pad(x, [1, 1, 1, 1, 0, 0, 0, 0])
    return xp.permute(0, 2, 3, 1).contiguous()[gb, gy, gx].permute(0, 3, 1, 2).contiguous()

def translate_pair(x, onehot, extra=None, p: float=1.0):
    nc, cc = (x.shape[1], onehot.shape[1])
    parts = [x, onehot.to(x.dtype)]
    if extra is not None:
        parts.append(extra.unsqueeze(1).to(x.dtype))
    stack = _rand_translation(torch.cat(parts, dim=1), p=p)
    x, onehot = (stack[:, :nc], stack[:, nc:nc + cc])
    if extra is not None:
        extra = stack[:, nc + cc]
    return (x.contiguous(), onehot.argmax(1), extra)
