import collections
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from . import phenobench as pb
R = 512
POS = ((0, 0), (0, 1), (1, 0), (1, 1))
SPLITS = {'train': ('train_1', 'train_2'), 'val': ('val_1', 'val_2')}
N_UNIQUE = {'train': 1819, 'val': 1010}
SEED, FRAC_2 = (0, 0.2)

def subset_of(name: str) -> str:
    return name.split('_')[2].split('.')[0]

def quad_name(tile: str, q: int) -> str:
    return f'{tile[:-4]}_q{q}.png'

def quad_seed(name: str, seed: int) -> int:
    return int(hashlib.sha1(f'{name}|{seed}'.encode()).hexdigest()[:8], 16)

def _hash_tile(paths):
    img = np.asarray(Image.open(paths[0]).convert('RGB'))
    sem = pb.load_mask(paths[1])
    assert img.shape == (2 * R, 2 * R, 3) and sem.shape == (2 * R, 2 * R), paths[0]
    out = []
    for r, c in POS:
        box = np.s_[r * R:(r + 1) * R, c * R:(c + 1) * R]
        out.append((hashlib.md5(np.ascontiguousarray(img[box]).tobytes()).hexdigest(), hashlib.md5(np.ascontiguousarray(sem[box]).tobytes()).hexdigest()))
    return out

def _place(tiles: dict) -> dict:
    where = collections.defaultdict(list)
    for t, hs in tiles.items():
        for q, h in enumerate(hs):
            where[h[0]].append((t, q))
    first = min(tiles)
    pos, todo = ({first: (0, 0)}, [first])
    while todo:
        t = todo.pop()
        for q, h in enumerate(tiles[t]):
            cell = (pos[t][0] + POS[q][0], pos[t][1] + POS[q][1])
            for u, qu in where[h[0]]:
                p = (cell[0] - POS[qu][0], cell[1] - POS[qu][1])
                if u not in pos:
                    pos[u] = p
                    todo.append(u)
                elif pos[u] != p:
                    raise SystemExit(f'{u}: two grid positions, {pos[u]} and {p}')
    if len(pos) != len(tiles):
        raise SystemExit(f'subset {subset_of(first)}: {len(tiles) - len(pos)} tiles share no quadrant with the rest, so they have no position on its grid')
    r0, c0 = (min((p[0] for p in pos.values())), min((p[1] for p in pos.values())))
    return {t: (r - r0, c - c0) for t, (r, c) in pos.items()}

def catalogue(root: str, workers: int=8) -> list:
    out, cells_seen = ([], {})
    for source in SPLITS:
        pairs = pb.list_pairs(root, source)
        with ProcessPoolExecutor(workers) as ex:
            hashes = list(ex.map(_hash_tile, [(i, s) for i, s, _ in pairs], chunksize=8))
        by_subset = collections.defaultdict(dict)
        for (_, _, t), hs in zip(pairs, hashes):
            by_subset[subset_of(t)][t] = hs
        for subset in sorted(by_subset):
            tiles = by_subset[subset]
            cells = {}
            for t, (r, c) in sorted(_place(tiles).items()):
                for q, (h, hm) in enumerate(tiles[t]):
                    cell = cells.setdefault((r + POS[q][0], c + POS[q][1]), [h, hm, []])
                    if cell[0] != h:
                        raise SystemExit(f'{t} q{q}: a different photograph than the other copies of its cell')
                    if cell[1] != hm:
                        raise SystemExit(f'{t} q{q}: same photograph, different mask than its other copies')
                    cell[2].append([t, q])
            for (r, c), (h, _, copies) in cells.items():
                if h in cells_seen:
                    raise SystemExit(f'{copies[0]} also occurs in subset {cells_seen[h]}')
                cells_seen[h] = subset
                out.append({'name': quad_name(*copies[0]), 'source': source, 'subset': subset, 'row': r, 'col': c, 'copies': copies, 'md5': h})
        n = sum((e['source'] == source for e in out))
        if n != N_UNIQUE[source]:
            raise SystemExit(f'{root}/{source}: {n} unique quadrants, expected {N_UNIQUE[source]} (is it PhenoBench v1.1.0?)')
    return sorted(out, key=lambda e: e['name'])

def draw_splits(cat: list, seed: int=SEED, frac_2: float=FRAC_2) -> dict:
    out = {s: [] for pair in SPLITS.values() for s in pair}
    for source, (s1, s2) in SPLITS.items():
        rng = np.random.default_rng(seed)
        by_subset = collections.defaultdict(list)
        for e in cat:
            if e['source'] == source:
                by_subset[e['subset']].append(e['name'])
        for subset in sorted(by_subset):
            names = sorted(by_subset[subset])
            perm = rng.permutation(len(names))
            k = round(frac_2 * len(names))
            out[s2] += [names[i] for i in perm[:k]]
            out[s1] += [names[i] for i in perm[k:]]
    return {s: sorted(v) for s, v in out.items()}

def splits_doc(cat: list, splits: dict, seed: int=SEED, frac_2: float=FRAC_2) -> dict:
    subset = {e['name']: e['subset'] for e in cat}
    per = collections.defaultdict(dict)
    for s, names in splits.items():
        for sub, n in sorted(collections.Counter((subset[x] for x in names)).items()):
            per[sub][s] = n
    return {'meta': {'rule': 'genai_models.data.quadrants.draw_splits', 'seed': seed, 'frac_2': frac_2, 'counts': {s: len(v) for s, v in splits.items()}, 'per_subset': dict(sorted(per.items()))}, **splits}

def catalogue_doc(cat: list) -> dict:
    per = collections.Counter(((e['source'], e['subset']) for e in cat))
    return {'meta': {'rule': 'genai_models.data.quadrants.catalogue', 'counts': {s: sum((e['source'] == s for e in cat)) for s in SPLITS}, 'subsets': {s: {sub: n for (src, sub), n in sorted(per.items()) if src == s} for s in SPLITS}}, 'quadrants': cat}

def dump(doc: dict, path: str, list_key: str=''):
    if not list_key:
        s = json.dumps(doc, indent=1)
    else:
        head = json.dumps({k: v for k, v in doc.items() if k != list_key}, indent=1)[:-2]
        rows = ',\n  '.join((json.dumps(e) for e in doc[list_key]))
        s = f'{head},\n "{list_key}": [\n  {rows}\n ]\n}}'
    with open(path, 'w') as f:
        f.write(s + '\n')

def load_catalogue(path: str) -> dict:
    return {e['name']: e for e in json.load(open(path))['quadrants']}

def load_split(path: str, split: str) -> list:
    doc = json.load(open(path))
    if split not in doc or split == 'meta':
        raise SystemExit(f"{path} has no split {split!r}; one of {', '.join((k for k in doc if k != 'meta'))}")
    return list(doc[split])
