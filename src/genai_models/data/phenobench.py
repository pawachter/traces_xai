import os
import numpy as np
from PIL import Image
NUM_CLASSES = 3
CLASS_NAMES = ('soil', 'crop', 'weed')
N_TILES = {'train': 1407, 'val': 772}
_REMAP = np.array([0, 1, 2, 1, 2], dtype=np.uint8)
PALETTE = np.array([[0, 0, 0], [0, 255, 0], [255, 0, 255]], dtype=np.uint8)
STAGE = {'05-15': 'early', '05-26': 'mid', '06-05': 'late'}
STAGES = ('early', 'mid', 'late')

def remap(sem: np.ndarray) -> np.ndarray:
    return _REMAP[np.clip(sem, 0, 4)]

def date_of(name: str) -> str:
    return name[:5]

def stage_of(name: str) -> str:
    return STAGE.get(date_of(name), 'mid')

def caption_for(name: str) -> str:
    return f'top-down photograph of a sugar beet field, growth stage {stage_of(name)}, soil background'

def list_pairs(root: str, split: str='train'):
    img_dir = os.path.join(root, split, 'images')
    sem_dir = os.path.join(root, split, 'semantics')
    out = []
    for f in sorted(os.listdir(img_dir)):
        if not f.endswith('.png'):
            continue
        s = os.path.join(sem_dir, f)
        if os.path.exists(s):
            out.append((os.path.join(img_dir, f), s, f))
    return out

def load_mask(sem_path: str) -> np.ndarray:
    sem = np.array(Image.open(sem_path))
    if sem.ndim > 2:
        sem = sem[:, :, 0]
    return remap(sem)

def load_pair(img_path: str, sem_path: str):
    return (Image.open(img_path).convert('RGB'), load_mask(sem_path))
