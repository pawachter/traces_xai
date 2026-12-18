import json
import os
import numpy as np
import torch
from genai_models import config
from genai_models.archive import step_of
from genai_models.data import phenobench as pb
from genai_models.data.index import image_path, quad_dir
from genai_models.data.quadrants import load_split
from genai_models.eval import metrics as M
WEED_FLOOR, CROP_FLOOR = (0.85, 0.9)
SAT_TOL = 0.1
MEM_TOL = 0.05
COLLAPSE_LPIPS = 0.01
D_MAX, ABSD_MIN, RT_PIN, WINDOW = (1.5, 1.0, 0.95, 2500)
TEXT_GRID, MASK_GRID = ((1.0, 2.0, 4.0, 6.0), (1.0, 1.5, 2.0, 2.5, 4.0))
COLOUR_BAND_ARMS = ('dif_pix',)
COLOUR_TOL = {'soil': (0.05, 0.16), 'crop': (0.05, 0.15), 'weed': (0.1, 0.24)}
BAND = (0.9, 1.1)
LEGACY_TEXT = {'dif_unet': 6.0, 'dif_dit': 4.0}
SCALE_MASK = 4.0
PROBE_N, STRIP_N = (100, 24)
SELECT_SPLIT = 'train_2'
DATES = M.DATES

def stratified(names, n: int, seed: int) -> list:
    by = {d: sorted((x for x in names if pb.date_of(x) == d)) for d in DATES}
    rng = np.random.default_rng(seed)
    out = []
    for i, d in enumerate(DATES):
        k = n // len(DATES) + (1 if i < n % len(DATES) else 0)
        out += list(rng.choice(by[d], size=min(k, len(by[d])), replace=False))
    return sorted(out)

def cand_id(arm: str, ckpt: str, knob) -> str:
    stem = os.path.splitext(os.path.basename(ckpt))[0]
    if isinstance(knob, str):
        return f'{stem}_{knob}'
    if not isinstance(knob, tuple):
        return f'{stem}_cfg{knob:g}'
    t, m = knob
    return f'{stem}_cfg{m:g}' if t == LEGACY_TEXT[arm] else f'{stem}_t{t:g}_cfg{m:g}'

def kind_of(cfg: dict) -> str:
    return 'weights' if cfg['family'] == 'gan' else 'tm' if 'cfg_text' in cfg['sample'] else 'm'

def knob_of(c: dict):
    if 'weights' in c:
        return c['weights']
    return (c['cfg_text'], c['cfg_mask']) if 'cfg_text' in c else c['cfg_mask']

def colour_gate(stats, real) -> dict:
    cells = []
    for dt in DATES:
        for cn, v in stats[dt]['colour'].items():
            r = real[dt]['colour'][cn]
            for ch, name in enumerate('RGB'):
                dm = v['mean'][ch] - r['mean'][ch]
                ds = v['std'][ch] / max(r['std'][ch], 1e-06) - 1.0
                cells += [(abs(dm) / COLOUR_TOL[cn][0], 'mean', dm, f'{dt}/{cn}/{name}'), (abs(ds) / COLOUR_TOL[cn][1], 'std', ds, f'{dt}/{cn}/{name}')]
    worst = {k: max((c for c in cells if c[1] == k)) for k in ('mean', 'std')}
    by_class = {cn: {k: max((abs(c[2]) for c in cells if c[1] == k and f'/{cn}/' in c[3])) for k in ('mean', 'std')} for cn in COLOUR_TOL}
    return {'ok': max((c[0] for c in cells)) <= 1.0, **{f'worst_{k}': {'dev': w[2], 'x_tol': w[0], 'at': w[3]} for k, w in worst.items()}, 'by_class': by_class}

def band_gate(stats, ref) -> dict:
    ratio = {dt: stats[dt]['lap']['all'] / ref[dt]['lap']['all'] for dt in DATES}
    by_class = {f'{dt}/{cn}': v / ref[dt]['lap'][cn] for dt in DATES for cn, v in stats[dt]['lap'].items() if cn != 'all' and cn in ref[dt]['lap']}
    return {'ok': all((BAND[0] <= r <= BAND[1] for r in ratio.values())), 'ratios': ratio, 'min': min(ratio.values()), 'max': max(ratio.values()), 'by_class': by_class}

class Selection:

    def __init__(self, a, cfg):
        self.a, self.cfg = (a, cfg)
        self.paths = {k: config.resolve_path(v) for k, v in cfg['paths'].items()}
        self.cache = self.paths['cache']
        self.gan = cfg['family'] == 'gan'
        self.kind = kind_of(cfg)
        self.colour_band = a.model in COLOUR_BAND_ARMS
        self.split2 = stratified(load_split(self.paths['splits'], SELECT_SPLIT), a.limit, 0) if a.limit else load_split(self.paths['splits'], SELECT_SPLIT)
        train = load_split(self.paths['splits'], cfg['data']['train_split'])
        self.probe1 = stratified(train, PROBE_N, 0)
        self.probe2 = stratified(self.split2, PROBE_N, 0)
        self.strip = stratified(self.split2, STRIP_N, 1)
        self._renderer, self._meters = ((None, None, None), None)

    def check_sampler(self, out, knob):
        smp = os.path.join(out, 'sampler.json')
        img = os.path.join(out, 'images')
        has_images = os.path.isdir(img) and os.listdir(img)
        if self.kind == 'm':
            if os.path.exists(smp):
                m = float(json.load(open(smp))['cfg_mask'])
                if m != knob:
                    raise SystemExit(f'{out} was rendered at cfg_mask {m:g}, not at {knob:g}')
            elif has_images:
                raise SystemExit(f'{out} holds renders but no sampler.json')
        elif os.path.exists(smp):
            s = json.load(open(smp))
            if (float(s['cfg_text']), float(s['cfg_mask'])) != knob:
                raise SystemExit(f"{out} was rendered at cfg_text {s['cfg_text']}, cfg_mask {s['cfg_mask']}, not at {knob}")
        elif knob[0] != LEGACY_TEXT[self.a.model] and has_images:
            raise SystemExit(f'{out} holds renders but no sampler.json, and cfg_text {knob[0]:g} is not the legacy {LEGACY_TEXT[self.a.model]:g}')

    def guidance(self, knob) -> dict:
        return {'cfg_text': knob[0], 'cfg_mask': knob[1]} if self.kind == 'tm' else {'cfg_mask': knob}

    def render(self, ckpt, knob, seed, split, names, out):
        from traces_xai.artifacts import bind, digest
        bind(out, {'checkpoint': digest(ckpt), 'knob': knob, 'seed': seed, 'split': split, 'names': list(names), 'configuration': self.cfg, 'prepared': digest(os.path.join(self.cache, 'prepared.json'))})
        if not self.gan:
            self.check_sampler(out, knob)
        todo = [n for n in names if not os.path.exists(os.path.join(out, 'images', n))]
        if not todo:
            return out
        print(f'[render] {os.path.relpath(out, self.a.out)}: {len(todo)} quadrants', flush=True)
        from genai_models.sampling.render import build_renderer, render_quadrants
        if self._renderer[0] != (ckpt, knob):
            self._renderer = (None, None, None)
            torch.cuda.empty_cache()
            self._renderer = ((ckpt, knob), *build_renderer(self.a.model, self.cfg, ckpt, knob if self.gan else '', self.a.device, **{} if self.gan else self.guidance(knob)))
        os.makedirs(out, exist_ok=True)
        json.dump(self._renderer[2], open(os.path.join(out, 'sampler.json'), 'w'), indent=1)
        render_quadrants(self._renderer[1], self.cache, todo, out, seed, write_masks=False)
        return out

    def meters(self):
        if self._meters is None:
            from genai_models.eval.critic import Critic
            self._meters = {'inc': M.inception(self.a.device), 'lp': M.lpips_net(self.a.device), 'critic': Critic(self.paths['critic'], self.a.device)}
        return self._meters

    def feats(self, img_dir, names):
        return M.features([os.path.join(img_dir, n) for n in names], self.meters()['inc'], self.a.device)

    def real(self):
        if hasattr(self, '_real'):
            return self._real
        path = os.path.join(self.a.out, 'real_train_2.json')
        feats = os.path.join(self.a.out, 'real_train_2_feats.npy')
        img_dir, mask_dir = (os.path.join(quad_dir(self.cache), s) for s in ('images', 'semantics'))
        critic = {'path': self.paths['critic'], 'mtime': os.path.getmtime(self.paths['critic'])}
        if not os.path.exists(path):
            np.save(feats, self.feats(img_dir, self.split2))
            json.dump({'saturation': M.saturation(img_dir, mask_dir, self.split2), 'iou': M.iou_by_date(self.meters()['critic'], img_dir, mask_dir, self.split2), 'critic': critic}, open(path, 'w'), indent=1)
        r = json.load(open(path))
        if self.colour_band and 'stats' not in r:
            r['stats'] = M.gate_stats(img_dir, mask_dir, self.split2)
            json.dump(r, open(path, 'w'), indent=1)
        self._real = {**r, 'feats': np.load(feats)}
        if self._real['critic'] != critic:
            raise SystemExit(f"{self.a.out} was scored with another critic ({self._real['critic']}); select into a fresh --out")
        return self._real

    def score(self, d, stats=False):
        path = os.path.join(d, 'scores.json')
        img_dir, mask_dir = (os.path.join(d, 'images'), os.path.join(quad_dir(self.cache), 'semantics'))
        if os.path.exists(path):
            s = json.load(open(path))
        else:
            real, names = (self.real(), self.split2)
            f = self.feats(img_dir, names)
            idx = M.by_date(names)
            kid = {dt: M.kid(real['feats'][idx[dt]], f[idx[dt]]) for dt in DATES}
            strip = [os.path.join(img_dir, n) for n in self.strip]
            pairs = [(strip[i], strip[j]) for i in range(len(strip)) for j in range(i + 1, len(strip))]
            s = {'kid': kid, 'kid_mean': float(np.mean([kid[dt]['kid'] for dt in DATES])), 'saturation': M.saturation(img_dir, mask_dir, names), 'iou': M.iou_by_date(self.meters()['critic'], img_dir, mask_dir, names), 'collapse_min_lpips': min(M.lpips_pairs(self.meters()['lp'], pairs, self.a.device), default=float('inf'))}
            json.dump(s, open(path, 'w'), indent=1)
        if stats and 'stats' not in s:
            s['stats'] = M.gate_stats(img_dir, mask_dir, self.split2)
            json.dump(s, open(path, 'w'), indent=1)
        return s

    def memorisation(self, d1, d2):
        path = os.path.join(os.path.dirname(d1), 'memorisation.json')
        if not os.path.exists(path):

            def med(d, names):
                return float(np.median(M.lpips_pairs(self.meters()['lp'], [(os.path.join(d, 'images', n), image_path(self.cache, n)) for n in names], self.a.device)))
            json.dump({'train_1': med(d1, self.probe1), SELECT_SPLIT: med(d2, self.probe2)}, open(path, 'w'), indent=1)
        m = json.load(open(path))
        gap = m['train_1'] - m[SELECT_SPLIT]
        return {**m, 'gap': gap, 'ok': gap >= -MEM_TOL}

    def health(self, ckpt):
        log = os.path.join(self.a.run, 'log.jsonl')
        rows = {}
        if os.path.exists(log):
            for ln in open(log):
                r = json.loads(ln)
                rows[r['it']] = r
        it = step_of(ckpt)
        sel = [r for k, r in rows.items() if abs(k - it) <= WINDOW]
        if not sel:
            return {'ok': False, 'why_not': [f'no rows of {log} within {WINDOW} iterations']}
        w = {k: float(np.mean([r[k] for r in sel])) for k in ('d', 'absd', 'rt')}
        bad = ([f"D loss {w['d']:.2f} >= {D_MAX}"] if w['d'] >= D_MAX else []) + ([f"|d| {w['absd']:.2f} < {ABSD_MIN}"] if w['absd'] < ABSD_MIN else []) + ([f"rt pinned at {w['rt']:+.2f}"] if abs(w['rt']) >= RT_PIN else [])
        return {'ok': not bad, 'why_not': bad, 'window': {k: round(v, 3) for k, v in w.items()}}

    def evaluate(self, ckpt, knob, seed=0, gates=True):
        cid = cand_id(self.a.model, ckpt, knob)
        root = os.path.join(self.a.out, cid)
        d2 = self.render(ckpt, knob, seed, SELECT_SPLIT, self.split2, os.path.join(root, f'{SELECT_SPLIT}_s{seed}'))
        s = self.score(d2, stats=gates and self.colour_band)
        c = {'id': cid if seed == 0 else f'{cid}_s{seed}', 'ckpt': os.path.basename(ckpt), 'step': step_of(ckpt), **({'weights': knob} if self.kind == 'weights' else self.guidance(knob)), 'seed': seed, 'kid': {dt: s['kid'][dt]['kid'] for dt in DATES}, 'kid_mean': s['kid_mean'], 'iou': s['iou']}
        if not gates:
            return c
        real = self.real()
        adh = {dt: {'weed_x': s['iou'][dt]['weed'] / max(real['iou'][dt]['weed'], 1e-06), 'crop_x': s['iou'][dt]['crop'] / max(real['iou'][dt]['crop'], 1e-06)} for dt in DATES}
        sat = {f'{dt}/{cl}': v - real['saturation'][dt][cl] for dt, cs in s['saturation'].items() for cl, v in cs.items()}
        d1 = self.render(ckpt, knob, 0, self.cfg['data']['train_split'], self.probe1, os.path.join(root, 'train_1_probe_s0'))
        g = {'adherence': {'ok': all((r['weed_x'] >= WEED_FLOOR and r['crop_x'] >= CROP_FLOOR for r in adh.values())), 'dates': adh}, 'colour': {'ok': max(map(abs, sat.values())) <= SAT_TOL, 'max_abs': max(map(abs, sat.values())), 'diffs': sat}, 'collapse': {'ok': s['collapse_min_lpips'] >= COLLAPSE_LPIPS, 'min_pairwise_lpips': s['collapse_min_lpips']}, 'memorisation': self.memorisation(d1, d2)}
        if self.colour_band:
            g['colour_ms'] = colour_gate(s['stats'], real['stats'])
            g['fine_band'] = band_gate(s['stats'], real['stats'])
        if self.gan:
            g['health'] = self.health(ckpt)
        return {**c, 'gates': g, 'ok': all((x['ok'] for x in g.values()))}
