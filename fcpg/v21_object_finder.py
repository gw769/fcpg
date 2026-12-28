"""A learned object finder on the system's own DINO patches: no SAM and no colour at inference (training overhaul doc
section 17.34; SAM only labels the training data, the model and the robot run without it).

Input: the frozen DINO wrist tokens the system already computes (DINOv2-S/14 [256, 384]: 16 x 16 patches of the
letterbox224 image; a finder made with encoder='dinov3_vitl16' reads the DINOv3-L tokens [196, 1024] of the same image,
section 17.56, and records that in its config) and a reference vector for the object to find, the mean token under that object's outline in images where the
robot holds it (Archive: the same grasp's held images; the fish: demonstrations 0 and 1). Output: mask logits on a
64 x 64 grid over the letterbox224 image (cells of 3.5 px). geometry() turns a probability map into found / centre /
extents in letterbox224 pixels. SAM 3 only made the training outlines (Archive labels, analysis/v21/archive_outline_
label.py; the fish, analysis/v21/demo_fish_masks.py).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .v21_encoder import ENCODERS

DEFAULT_ENCODER = 'dinov2_vits14'
GRID, DIM = ENCODERS[DEFAULT_ENCODER]      # a finder's own grid and width: ObjectFinder.grid / .dim
SIDE = 224
OUT = 64
CELL_PX = SIDE / OUT
FOUND = .5                 # a cell belongs to the object at probability >= FOUND
AGREE_PX = 8.              # two finders localize the same object: distance of their centres (half a patch of the encoder)
MIN_CELLS = 2              # and the object is found when at least MIN_CELLS cells do
ASPECTS = (4 / 3, 16 / 9, 16 / 10, 5 / 4, 3 / 2, 1.)
SNAP = .02                 # an image whose aspect is this close to a common camera aspect has that aspect


class _Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, padding=1)
        self.norm = nn.GroupNorm(8, width)

    def forward(self, x):
        return x + F.gelu(self.norm(self.conv(x)))


class ObjectFinder(nn.Module):
    """tokens [B, grid * grid, dim] (+ reference [B, dim]) -> mask logits [B, 64, 64]; grid and dim of the encoder the
    finder reads (DINOv2-S/14 16 x 16 x 384 unless made with encoder='dinov3_vitl16', 14 x 14 x 1024; section 17.56).
    conditional=False ignores the reference. presence=True (section 17.35) adds presence_logit(pooled, reference): is
    the object under the mask the one the reference describes (pooled = pool(tokens, patch weights of the mask))."""

    def __init__(self, width=192, blocks=3, conditional=True, presence=False, encoder=DEFAULT_ENCODER,
                 centre_presence=False, centre_anchor='attn14'):
        super().__init__()
        if encoder not in ENCODERS:
            raise ValueError(f'unknown encoder {encoder!r}')
        centre_anchor = str(centre_anchor)
        if centre_anchor not in ('attn14', 'mask64'):
            raise ValueError(f'unknown centre_anchor {centre_anchor!r}')
        self.encoder = encoder
        self.grid, self.dim = ENCODERS[encoder]
        width, blocks = int(width), int(blocks)
        if width % 8 != 0:
            raise ValueError(f'width must be divisible by 8 for GroupNorm(8, width), got {width}')
        self.config = dict(width=width, blocks=blocks, conditional=bool(conditional))
        if presence:
            self.config['presence'] = True
        if encoder != DEFAULT_ENCODER:          # DINOv2 finders keep the config they always had
            self.config['encoder'] = encoder
        self.centre_presence = bool(centre_presence)
        self.centre_anchor = centre_anchor
        if self.centre_presence:
            self.config['centre_presence'] = True
            if self.centre_anchor != 'attn14':
                self.config['centre_anchor'] = self.centre_anchor
        dim = self.dim
        self.norm_tokens = nn.LayerNorm(dim)
        self.norm_reference = nn.LayerNorm(dim)
        inputs = 3 * dim + 1 if conditional else dim
        self.embed = nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, width))
        self.context = nn.Sequential(*[_Block(width) for _ in range(blocks)])
        self.head = nn.Sequential(nn.Conv2d(width, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 1, 1))
        if presence:
            self.norm_pooled = nn.LayerNorm(dim)
            self.presence_net = nn.Sequential(nn.Linear(3 * dim + 1, width), nn.GELU(), nn.Linear(width, width),
                                              nn.GELU(), nn.Linear(width, 1))
        if self.centre_presence:
            coords = (torch.arange(self.grid, dtype=torch.float32) + .5) / float(self.grid)
            gy, gx = torch.meshgrid(coords, coords, indexing='ij')
            self.register_buffer('coord_grid', torch.stack((gx, gy), dim=0)[None], persistent=False)
            if self.centre_anchor == 'mask64':
                m_coords = (torch.arange(OUT, dtype=torch.float32) + .5) / float(OUT)
                m_gy, m_gx = torch.meshgrid(m_coords, m_coords, indexing='ij')
                self.register_buffer('mask_grid', torch.stack((m_gx, m_gy), dim=0)[None], persistent=False)
            self.centre_attn = nn.Conv2d(width + 2, 1, kernel_size=1)
            self.centre_mlp = nn.Sequential(nn.Linear(3 * width + 2, width), nn.GELU(), nn.Linear(width, 2))
            nn.init.zeros_(self.centre_mlp[-1].weight)
            nn.init.zeros_(self.centre_mlp[-1].bias)
            self.pres_mlp = nn.Sequential(nn.Linear(3 * width + 4, width), nn.GELU(), nn.Linear(width, 1))

    def presence_logit(self, pooled, reference):
        p, r = self.norm_pooled(pooled), self.norm_reference(reference)
        cos = F.cosine_similarity(pooled, reference, dim=-1, eps=1e-6)[:, None]
        return self.presence_net(torch.cat((p, r, p * r, cos), -1))[:, 0]

    def _trunk_and_mask(self, tokens, reference=None):
        b = tokens.shape[0]
        t = self.norm_tokens(tokens)
        cos = None
        if self.config['conditional']:
            if reference is None:
                raise ValueError('a conditional finder needs the reference vector')
            r = self.norm_reference(reference)[:, None, :].expand_as(t)
            cos = F.cosine_similarity(tokens, reference[:, None, :], dim=-1, eps=1e-6)
            x = torch.cat((t, r, t * r, cos[..., None]), -1)
        else:
            x = t
        x = self.embed(x).transpose(1, 2).reshape(b, -1, self.grid, self.grid)
        feat = self.context(x)
        up = F.interpolate(feat, size=(OUT, OUT), mode='bilinear', align_corners=False)
        return feat, self.head(up)[:, 0], cos

    def forward(self, tokens, reference=None):
        return self._trunk_and_mask(tokens, reference)[1]

    def forward_full(self, tokens, reference=None):
        if not self.centre_presence:
            raise RuntimeError('forward_full requires centre_presence=True')
        feat, mask_logits, cos = self._trunk_and_mask(tokens, reference)
        b = feat.shape[0]
        grid_xy = self.coord_grid.expand(b, -1, -1, -1).to(dtype=feat.dtype)
        attn_logits = self.centre_attn(torch.cat((feat, grid_xy), dim=1)).reshape(b, 1, -1)
        attn = F.softmax(attn_logits.float(), dim=-1).to(dtype=feat.dtype)
        f_attn = (feat.reshape(b, feat.shape[1], -1) * attn).sum(dim=-1)
        attn_anchor = (grid_xy.reshape(b, 2, -1) * attn).sum(dim=-1)
        f_mean = feat.mean(dim=(2, 3))
        f_max = feat.amax(dim=(2, 3))
        ml_f = mask_logits.float()
        mprob = torch.sigmoid(ml_f)
        if self.centre_anchor == 'mask64':
            mass = mprob.sum(dim=(1, 2))
            mgrid = self.mask_grid.to(device=mprob.device, dtype=torch.float32)
            m_cen = (mprob[:, None] * mgrid).sum(dim=(2, 3)) / mass.clamp_min(1e-6)[:, None]
            anchor_f = torch.where(mass[:, None] > 1e-6, m_cen, attn_anchor.float()).detach()
            delta = self.centre_mlp(torch.cat((f_attn, f_mean, f_max, anchor_f.to(dtype=feat.dtype)), dim=-1))
            centre_norm = anchor_f + delta.float()
        else:
            delta = self.centre_mlp(torch.cat((f_attn, f_mean, f_max, attn_anchor), dim=-1))
            anchor_f = attn_anchor.float()
            centre_norm = anchor_f + delta.float()
        if cos is not None:
            cos_f = cos.float()
            max_cos = cos_f.amax(dim=-1, keepdim=True)
            top4_cos = cos_f.topk(min(4, cos_f.shape[-1]), dim=-1).values.mean(dim=-1, keepdim=True)
        else:
            max_cos = torch.zeros((b, 1), device=feat.device, dtype=torch.float32)
            top4_cos = torch.zeros((b, 1), device=feat.device, dtype=torch.float32)
        max_mlog = ml_f.amax(dim=(1, 2)).unsqueeze(-1)
        mean_mprob = mprob.mean(dim=(1, 2)).unsqueeze(-1)
        pres_in = torch.cat((f_attn.float(), f_mean.float(), f_max.float(), max_cos, top4_cos, max_mlog, mean_mprob),
                            dim=-1).to(dtype=feat.dtype)
        presence_logit = self.pres_mlp(pres_in)[:, 0].float()
        return dict(mask_logits=mask_logits, centre_norm=centre_norm,
                    presence_logit=presence_logit, anchor_norm=anchor_f)


def pool(tokens, weights):
    """The mean token under patch weights: tokens [B, grid * grid, dim], weights [B, grid, grid] -> [B, dim] (zeros
    when empty)."""
    w = weights.reshape(weights.shape[0], -1, 1).to(tokens.dtype)
    return (w * tokens).sum(1) / w.sum(1).clamp_min(1e-6)


def area_pool(cover, grid=GRID):
    """Area fractions on the 64 x 64 grid [B, 64, 64] -> their mean over each patch of a grid x grid encoder [B, grid,
    grid] (DINOv2: exact 4 x 4 cells; DINOv3-L's 14 x 14 patches do not divide 64: adaptive bins of 4-5 cells)."""
    x = cover.float()[:, None]
    return (F.avg_pool2d(x, OUT // grid) if OUT % grid == 0 else F.adaptive_avg_pool2d(x, grid))[:, 0]


def patch_weights(prob, threshold=FOUND, grid=GRID):
    """A mask on the 64 x 64 grid (probability >= threshold) as area weights of the grid x grid patches: [B, 64, 64]
    -> [B, grid, grid]."""
    return area_pool(prob >= threshold, grid)


def loss(logits, target, positive):
    """Per-cell cross entropy against the outline's area fractions, plus a soft overlap (Dice) term on images that show
    the object; positive [B] bool."""
    target = target.float()
    bce = F.binary_cross_entropy_with_logits(logits.float(), target, reduction='none').mean((1, 2))
    p = torch.sigmoid(logits.float())
    inter = (p * target).sum((1, 2))
    dice = 1. - (2. * inter + 1.) / (p.sum((1, 2)) + target.sum((1, 2)) + 1.)
    return (bce + positive.float() * dice).mean()


def snap_aspect(h, w):
    a = float(w) / float(h)
    for c in ASPECTS + tuple(1. / v for v in ASPECTS[:-1]):
        if abs(a / c - 1.) < SNAP:
            return c
    return a


def letterbox_coverage(mask, picture_hw=None):
    """A mask over an image (any resolution with that image's aspect, e.g. the outline labeller's quarter size; the
    aspect from picture_hw when given) -> float [224, 224] coverage in the letterbox the DINO caches used
    (fcpg/lerobot_archive.letterbox_rgb: long side 224, centred)."""
    import cv2
    mask = np.asarray(mask, np.float32)
    h, w = picture_hw if picture_hw is not None else mask.shape
    a = snap_aspect(h, w)
    if a >= 1:
        cw, ch = SIDE, max(1, int(round(SIDE / a)))
    else:
        cw, ch = max(1, int(round(SIDE * a))), SIDE
    out = np.zeros((SIDE, SIDE), np.float32)
    left, top = (SIDE - cw) // 2, (SIDE - ch) // 2
    out[top:top + ch, left:left + cw] = cv2.resize(mask, (cw, ch), interpolation=cv2.INTER_AREA)
    return out


def targets(coverage224, grid=GRID):
    """(area fractions [64, 64], patch coverage [grid, grid]) of a [224, 224] coverage."""
    import cv2
    c = np.asarray(coverage224, np.float32)
    return (cv2.resize(c, (OUT, OUT), interpolation=cv2.INTER_AREA),
            cv2.resize(c, (grid, grid), interpolation=cv2.INTER_AREA))


def reference(tokens, coverage):
    """Mean token under the outline: tokens [n, grid * grid, dim], coverage [n, grid, grid] -> [dim] float32, or None
    when the outlines cover less than one patch in all."""
    w = np.asarray(coverage, np.float64).reshape(len(coverage), -1)
    total = w.sum()
    if total < 1.:
        return None
    acc = np.zeros(np.shape(tokens)[-1], np.float64)
    for k in range(len(w)):
        if w[k].sum() > 0:
            acc += (w[k][:, None] * np.asarray(tokens[k], np.float64)).sum(0)
    return (acc / total).astype(np.float32)


def _surest_component(prob):
    """Keep only the 8-connected component of prob >= FOUND with the highest probability anywhere in it. Not the largest: of
    a small object that lies far away, something bigger that is marked faintly as well would take the place."""
    import cv2
    mask = (prob >= FOUND).astype(np.uint8)
    n_cc, labels = cv2.connectedComponents(mask, connectivity=8)
    if n_cc <= 2:
        return prob
    best = max(range(1, n_cc), key=lambda cc: float(prob[labels == cc].max()))
    return np.where(labels == best, prob, 0.)


def geometry(prob, *, single_component=False):
    """A probability map [64, 64] -> dict(found, cells, peak, score, centre_px, length_px, width_px, theta) in letterbox224
    pixels (centre as (x, y)); centre and extents only when found. With single_component=True, isolated secondary
    islands are dropped before fitting the single target's centre and principal axes."""
    prob = np.asarray(prob, np.float64)
    if single_component:
        prob = _surest_component(prob)
    keep = prob >= FOUND
    cells = int(keep.sum())
    out = dict(found=cells >= MIN_CELLS, cells=cells, peak=float(prob.max()))
    if not out['found']:
        return out
    ys, xs = np.nonzero(keep)
    w = prob[ys, xs]
    x, y = (xs + .5) * CELL_PX, (ys + .5) * CELL_PX
    cx, cy = float((w * x).sum() / w.sum()), float((w * y).sum() / w.sum())
    cov = np.cov(np.stack((x - cx, y - cy)), aweights=w, bias=True)
    values, vectors = np.linalg.eigh(cov)
    major = vectors[:, 1]
    out.update(score=float(w.mean()), centre_px=(cx, cy), length_px=float(np.sqrt(12. * max(values[1], 0.))),
               width_px=float(np.sqrt(12. * max(values[0], 0.))), theta=float(np.arctan2(major[1], major[0])))
    return out


def coverage_centre(cover64):
    """Area-weighted centre (x, y) in letterbox224 pixels of a [64, 64] area-fraction map, or None when empty."""
    c = np.asarray(cover64, np.float64)
    if c.sum() <= 0:
        return None
    ys, xs = np.mgrid[:OUT, :OUT]
    return (float(((xs + .5) * CELL_PX * c).sum() / c.sum()), float(((ys + .5) * CELL_PX * c).sum() / c.sum()))


def save(path, model, **record):
    torch.save(dict(config=model.config, state=model.state_dict(), **record), path)


def load(path, device='cpu'):
    blob = torch.load(path, map_location=device, weights_only=False)
    model = ObjectFinder(**blob['config']).to(device).eval()
    model.load_state_dict(blob['state'])
    return model, blob


REFERENCE_SCHEMA_V1 = 'v21-finder-references-v1'
REFERENCE_SCHEMA_V2 = 'v21-finder-references-v2'
REFERENCE_SCHEMA_V3 = 'v21-finder-references-v3'
REFERENCE_SCHEMA_V4 = 'v21-finder-references-v4'
REFERENCE_SCHEMA_V5 = 'v21-finder-references-v5'
REFERENCE_SCHEMA_V6 = 'v21-finder-references-v6'
REFERENCE_SCHEMA = REFERENCE_SCHEMA_V6
SUPPORTED_REFERENCE_SCHEMAS = (
    REFERENCE_SCHEMA_V1, REFERENCE_SCHEMA_V2, REFERENCE_SCHEMA_V3,
    REFERENCE_SCHEMA_V4, REFERENCE_SCHEMA_V5, REFERENCE_SCHEMA_V6,
)
REFERENCE_KEYS = ('fish_reference', 'column_reference', 'wrist_box_reference', 'column_box_reference')
PRESENCE_THRESHOLD_KEYS = {k: f'{k}_presence_threshold' for k in REFERENCE_KEYS}
PRESENCE_FALLBACK_MISSING_REASON = 'fallback_missing_in_reference_file'
PRESENCE_FALLBACK_DEFAULT_REASON = 'fallback_default_0p5'


def demonstrated_presence_threshold(pos_logits, neg_logits, *, default=FOUND):
    """Zero-parameter demonstrated presence decision point: the midpoint of the logit medians.

    z* = 0.5 * (median(z_pos) + median(z_neg)), threshold = sigmoid(z*).
    Exact shift/scale equivariance in logit space, class-imbalance invariance, and 50% breakdown point
    (robust to tiny border-sliver positive frames). Falls back to default (0.5) with a recorded reason
    whenever either side has 0 finite frames or medians are not separated (med_pos <= med_neg)."""
    import math
    pos = np.asarray(pos_logits, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_logits, dtype=np.float64).reshape(-1)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    n_pos, n_neg = int(len(pos)), int(len(neg))
    if n_pos == 0 and n_neg == 0:
        return dict(threshold=float(default), logit=0.0, reason='fallback_no_demo_frames', n_pos=0, n_neg=0)
    if n_neg == 0:
        return dict(threshold=float(default), logit=0.0, reason='fallback_no_neg_demo_frames', n_pos=n_pos, n_neg=0)
    if n_pos == 0:
        return dict(threshold=float(default), logit=0.0, reason='fallback_no_pos_demo_frames', n_pos=0, n_neg=n_neg)
    med_p = float(np.median(pos))
    med_n = float(np.median(neg))
    if med_p <= med_n:
        return dict(threshold=float(default), logit=0.0, reason='fallback_non_separated_demo_medians',
                    n_pos=n_pos, n_neg=n_neg, pos_logit_median=med_p, neg_logit_median=med_n)
    z_star = 0.5 * (med_p + med_n)
    thr = (1.0 / (1.0 + math.exp(-z_star))) if z_star >= 0.0 else (math.exp(z_star) / (1.0 + math.exp(z_star)))
    thr = float(np.clip(thr, 1e-6, 1.0 - 1e-6))
    return dict(threshold=thr, logit=float(z_star), reason='demo_logit_median_midpoint',
                n_pos=n_pos, n_neg=n_neg, pos_logit_median=med_p, neg_logit_median=med_n)


def _validate_presence_threshold(value, label='presence_threshold'):
    val = float(value)
    if not np.isfinite(val) or not (0.0 < val < 1.0):
        raise ValueError(f'{label} must be finite in (0, 1), got {value!r}')
    return val
TASK_GEOMETRY_KEYS = (
    'object_length_mm', 'object_width_mm', 'grasp_clearance_mm',
    'grasp_jaw_reading', 'grasp_jaw_gap_mm', 'container_length_mm', 'container_width_mm',
)
TASK_GEOMETRY_V3_KEYS = TASK_GEOMETRY_KEYS + ('closing_band_low_mm', 'closing_band_high_mm')
TASK_GEOMETRY_V4_KEYS = TASK_GEOMETRY_V3_KEYS + ('container_wall_height_mm',)
TASK_GEOMETRY_V5_KEYS = TASK_GEOMETRY_V4_KEYS + (
    'grasp_jaw_mid_clearance_mm', 'grasp_pitch_rad', 'grasp_hold_squeeze_units',
)
TASK_GEOMETRY_POSITIVE_KEYS = (
    'object_length_mm', 'object_width_mm', 'grasp_jaw_reading',
    'grasp_jaw_gap_mm', 'container_length_mm', 'container_width_mm', 'container_wall_height_mm',
    'grasp_jaw_mid_clearance_mm', 'grasp_hold_squeeze_units',
)


def load_references(path, *, require_geometry=False, require_closing_band=False, require_wall_height=False,
                    require_v5=False, require_v6=False):
    """Load a task finder-reference file (schemas v21-finder-references-v1..v6, allow_pickle=False).
    v1..v5 remain readable for legacy compatibility (missing presence thresholds fall back to 0.5 with
    recorded reason 'fallback_missing_in_reference_file'); v6 requires the four demonstrated
    *_presence_threshold fields alongside all v5 grasp-point geometry fields."""
    import json
    from pathlib import Path
    ref_path = Path(path)
    if not ref_path.is_file():
        raise FileNotFoundError(f'finder reference file not found: {ref_path}')
    with np.load(ref_path, allow_pickle=False) as z:
        schema = str(z['schema'].item()) if 'schema' in z.files else None
        if schema not in SUPPORTED_REFERENCE_SCHEMAS:
            raise ValueError(
                f'{ref_path}: unsupported schema {schema!r}, expected one of {SUPPORTED_REFERENCE_SCHEMAS!r}'
            )
        encoder = str(z['encoder'].item()) if 'encoder' in z.files else ''
        if encoder not in ENCODERS:
            raise ValueError(f'{ref_path}: unknown encoder {encoder!r}')
        _, dim = ENCODERS[encoder]
        refs = {}
        for key in REFERENCE_KEYS:
            if key not in z.files:
                raise ValueError(f'{ref_path}: missing required reference {key!r}')
            vec = np.asarray(z[key], np.float32)
            if vec.shape != (dim,) or not np.isfinite(vec).all():
                raise ValueError(f'{ref_path}: {key!r} must be finite float32 [{dim}], got {vec.shape}')
            refs[key] = vec
        provenance = json.loads(str(z['provenance'].item())) if 'provenance' in z.files else {}
        presence_meta = {}
        if 'presence_threshold_meta' in z.files:
            parsed_pm = json.loads(str(z['presence_threshold_meta'].item()))
            if not isinstance(parsed_pm, dict):
                raise ValueError(f'{ref_path}: presence_threshold_meta JSON must be a dict')
            presence_meta = parsed_pm
        presence_thresholds = {}
        presence_threshold_reasons = {}
        for key, tkey in PRESENCE_THRESHOLD_KEYS.items():
            if tkey in z.files:
                presence_thresholds[key] = _validate_presence_threshold(
                    np.asarray(z[tkey]).item(), f'{ref_path}:{tkey}'
                )
                entry_meta = presence_meta.get(key)
                reason = entry_meta.get('reason') if isinstance(entry_meta, dict) else None
                presence_threshold_reasons[key] = str(reason or 'reference_file')
            elif schema == REFERENCE_SCHEMA_V6:
                raise ValueError(f'{ref_path}: {schema} reference file missing required presence threshold {tkey!r}')
            else:
                presence_thresholds[key] = float(FOUND)
                presence_threshold_reasons[key] = PRESENCE_FALLBACK_MISSING_REASON
        if require_v6 and schema != REFERENCE_SCHEMA_V6:
            raise ValueError(f'{ref_path}: requires {REFERENCE_SCHEMA_V6!r}, got {schema!r}')
        task_geometry = None
        if schema in (REFERENCE_SCHEMA_V2, REFERENCE_SCHEMA_V3, REFERENCE_SCHEMA_V4,
                      REFERENCE_SCHEMA_V5, REFERENCE_SCHEMA_V6):
            geom = {}
            if 'task_geometry' in z.files:
                parsed = json.loads(str(z['task_geometry'].item()))
                if not isinstance(parsed, dict):
                    raise ValueError(f'{ref_path}: task_geometry JSON must be a dict')
                geom.update(parsed)
            req_keys = (
                TASK_GEOMETRY_V5_KEYS if schema in (REFERENCE_SCHEMA_V5, REFERENCE_SCHEMA_V6) else
                TASK_GEOMETRY_V4_KEYS if schema == REFERENCE_SCHEMA_V4 else
                TASK_GEOMETRY_V3_KEYS if schema == REFERENCE_SCHEMA_V3 else
                TASK_GEOMETRY_KEYS
            )
            for key in req_keys:
                if key not in z.files:
                    raise ValueError(f'{ref_path}: {schema} reference file missing required geometry key {key!r}')
                val = float(np.asarray(z[key]).item())
                if not np.isfinite(val):
                    raise ValueError(f'{ref_path}: non-finite {key!r}: {val}')
                if key in TASK_GEOMETRY_POSITIVE_KEYS and val <= 0.:
                    raise ValueError(f'{ref_path}: {key!r} must be > 0, got {val}')
                geom[key] = val
            if schema in (REFERENCE_SCHEMA_V5, REFERENCE_SCHEMA_V6):
                if abs(geom['grasp_pitch_rad']) > float(np.pi) + 1e-6:
                    raise ValueError(f"{ref_path}: grasp_pitch_rad out of [-pi, pi]: {geom['grasp_pitch_rad']}")
                geom.setdefault('closing_band_height_frame', 'jaw_midpoint')
            geom['reference_schema'] = schema
            if (schema in (REFERENCE_SCHEMA_V3, REFERENCE_SCHEMA_V4, REFERENCE_SCHEMA_V5, REFERENCE_SCHEMA_V6)
                    and geom['closing_band_low_mm'] > geom['closing_band_high_mm']):
                raise ValueError(
                    f"{ref_path}: closing_band_low_mm ({geom['closing_band_low_mm']}) > "
                    f"closing_band_high_mm ({geom['closing_band_high_mm']})"
                )
            if (require_closing_band
                    and schema not in (REFERENCE_SCHEMA_V3, REFERENCE_SCHEMA_V4, REFERENCE_SCHEMA_V5, REFERENCE_SCHEMA_V6)):
                raise ValueError(
                    f'{ref_path}: simulation path requires v3/v4/v5/v6 '
                    f'with closing_band_low_mm / closing_band_high_mm, got {schema!r}'
                )
            if (require_wall_height
                    and schema not in (REFERENCE_SCHEMA_V4, REFERENCE_SCHEMA_V5, REFERENCE_SCHEMA_V6)):
                raise ValueError(
                    f'{ref_path}: simulation path requires v4/v5/v6 with '
                    f'container_wall_height_mm, got {schema!r}'
                )
            if require_v5 and schema not in (REFERENCE_SCHEMA_V5, REFERENCE_SCHEMA_V6):
                raise ValueError(f'{ref_path}: requires {REFERENCE_SCHEMA_V5!r} or {REFERENCE_SCHEMA_V6!r}, got {schema!r}')
            task_geometry = geom
        elif require_geometry or require_closing_band or require_wall_height or require_v5 or require_v6:
            want = (
                REFERENCE_SCHEMA_V6 if require_v6 else
                REFERENCE_SCHEMA_V5 if require_v5 else
                REFERENCE_SCHEMA_V4 if require_wall_height else
                REFERENCE_SCHEMA_V3 if require_closing_band else
                REFERENCE_SCHEMA_V2
            )
            raise ValueError(
                f'{ref_path}: simulation path requires {want!r} with task_geometry, got {schema!r}'
            )
    return dict(
        path=str(ref_path), schema=schema, encoder=encoder, references=refs,
        provenance=provenance, task_geometry=task_geometry,
        presence_thresholds=presence_thresholds,
        presence_threshold_reasons=presence_threshold_reasons,
        presence_threshold_meta=presence_meta,
    )


SOURCE = 'learned_dino_finder'     # the record source of the service's wrist object token with this finder


def _encoder_base():
    from .v21_sam3_finder import Sam3ObjectRelativeEncoder
    return Sam3ObjectRelativeEncoder


def cut_off(outline, raw_size=(640, 480), margin=2):
    """Whether an outline [64, 64] comes within `margin` cells of the image's edge: only a part of the object is seen."""
    band = (SIDE - raw_size[1] * SIDE / raw_size[0]) / 2.
    top, bottom = int(np.ceil(band / 3.5)) + margin, int(np.floor((SIDE - band) / 3.5)) - margin
    ys, xs = np.nonzero(np.asarray(outline) >= .5)
    return bool(not len(ys) or ys.min() < top or ys.max() >= bottom or xs.min() < margin or xs.max() >= 64 - margin)


def _centre_presence_eval(model, x, ref, started, *, single_component=False, presence_threshold=FOUND):
    """Unified forward and geometry extraction for centre_presence=True finder heads
    (wrist fish, column fish, wrist/column box)."""
    import time
    thr = _validate_presence_threshold(presence_threshold, 'presence_threshold')
    out = model.forward_full(x, ref)
    prob = torch.sigmoid(out['mask_logits'].float())[0].cpu().numpy()
    presence = float(torch.sigmoid(out['presence_logit'].float())[0].cpu())
    centre_px = (out['centre_norm'][0].float().cpu().numpy() * float(SIDE)).astype(np.float64)
    g = geometry(prob, single_component=single_component)
    found = bool(presence >= thr and np.isfinite(centre_px).all())
    if single_component and g['found']:
        centre = [float(g['centre_px'][0]), float(g['centre_px'][1])]
    else:
        centre = [float(centre_px[0]), float(centre_px[1])]
    theta = float(g['theta']) if g['found'] else 0.
    return dict(
        prob=prob, g=g, presence=presence, presence_threshold=thr, found=found, centre=centre, theta=theta,
        axis_px=[float(np.cos(theta)), float(np.sin(theta))],
        length_px=float(g['length_px']) if g['found'] else 0.,
        width_px=float(g['width_px']) if g['found'] else 0.,
        model_s=round(time.perf_counter() - started, 4),
    )


class LearnedObjectRelativeEncoder(_encoder_base()):
    """Drop-in for the colour encoder (and the SAM 3 one, fcpg/v21_sam3_finder.Sam3ObjectRelativeEncoder, whose jaw
    projection, token conventions and score field it keeps): the outline comes from the learned finder on the frozen
    DINO tokens of the very exposure being encoded (tokens_of(): TrialOwner.capture sets last_dino_tokens before it
    encodes), with the task's reference vector made offline from its demonstrations. No SAM, no colour, no network.
    score_source: 'dino_pickup' for the colour token layout ('jaw', H1b), 'one' for the outline cue ('hold'), as the
    Archive cues had it."""

    def __init__(self, model_path, wrist_reference, kinematics, *, convention, tokens_of, hold_px=None,
                 reference=None, score_source=None, dino_tracker=None, device='cpu', place_finder=None, holding=None,
                 loaded=None, presence_threshold=None, presence_threshold_reason=None):
        from .so101_camera_calibration import ProjectionFit
        from .v21_sam3_finder import CONVENTIONS
        import json
        from pathlib import Path
        if convention not in CONVENTIONS:
            raise ValueError(f'unknown token convention {convention!r}')
        score_source = (dict(jaw='dino_pickup', hold='one')[convention] if score_source is None
                        else str(score_source))
        if score_source not in ('dino_pickup', 'one'):
            raise ValueError("the learned finder's score field is 'dino_pickup' or 'one'")
        if score_source == 'dino_pickup' and not callable(getattr(dino_tracker, 'locate_by_frozen_features', None)):
            raise ValueError("score source 'dino_pickup' needs the DINO tracker of the colour-era encoder")
        if convention == 'hold' and (hold_px is None or not np.isfinite(np.asarray(hold_px, np.float64)).all()):
            raise ValueError("the 'hold' convention needs the demonstrations' hold reference")
        self.device = torch.device(device)
        self.model, blob = load(model_path, self.device) if loaded is None else loaded
        reference = blob.get('fish_reference') if reference is None else reference
        if (self.model.config['conditional'] or self.model.config.get('presence')) and reference is None:
            raise ValueError('this finder needs the task reference vector')
        self.reference = None if reference is None else torch.as_tensor(np.asarray(reference, np.float32),
                                                                         device=self.device)[None]
        self.model_path, self.tokens_of = str(model_path), tokens_of
        self.encoder = self.model.encoder          # tokens_of() gives this encoder's tokens (the service picks them)
        self.score_source, self.dino_tracker = score_source, dino_tracker
        self.presence_threshold = _validate_presence_threshold(
            FOUND if presence_threshold is None else presence_threshold, 'fish_reference_presence_threshold'
        )
        self.presence_threshold_reason = str(
            presence_threshold_reason or (PRESENCE_FALLBACK_DEFAULT_REASON if presence_threshold is None else 'reference_file')
        )
        self.convention, self.anchor_word, self.threshold = convention, None, self.presence_threshold
        self.prompts, self.rule, self.mode, self.client, self.stream = [], 'learned', 'learned', None, 'wrist'
        self.hold_px = None if hold_px is None else np.asarray(hold_px, np.float64).reshape(2)
        calibration = json.loads(Path(wrist_reference).read_text(encoding='utf-8'))
        fits = calibration['fits']
        row = fits['wrist'] if isinstance(fits, dict) else next(r for r in fits if r.get('view') == 'wrist')
        self.wrist_fit = ProjectionFit('wrist', tuple(row['feature_names']),
                                       np.asarray(row['coefficients'], np.float64), float(row['ridge']))
        self.kinematics, self.wrist_reference, self.raw_frame = kinematics, str(wrist_reference), None
        self._colour_model = None
        self.tracker = None
        self.timings = []
        # section 17.117: where the held object goes, from the learned box finder on the same exposure's tokens
        if (place_finder is None) != (holding is None):
            raise ValueError('the place cue needs both the box finder and the holding test')
        if place_finder is not None and (convention != 'hold' or place_finder.encoder != self.encoder):
            raise ValueError("the place cue is the 'hold' convention on this encoder's own tokens")
        self.place_finder, self.holding = place_finder, holding
        self.clear_observation()

    def encode_place(self, wrist_rgb_letterbox224, q):
        """Where the held object goes (training overhaul doc section 17.117): the learned box finder on the wrist tokens
        of this very exposure, in this encoder's 'hold' convention against the same reference, score 1 (as the tables
        give it); zeros while nothing is held (the Archive taught the place cue during the carry only) and when the
        box is not found."""
        if self.place_finder is None:
            raise RuntimeError('this encoder was made without the box finder: no place cue')
        self.last_place_record = None
        if not self.holding():
            return np.zeros(8, np.float32)
        record = self.place_finder.record(np.asarray(self.tokens_of(), np.float32), 'wrist')
        self.last_place_record = record
        if not record.get('visible'):
            return np.zeros(8, np.float32)
        from .v21_sam3_finder import token
        return token(dict(cog_px=record['cog_px'], theta_image=record['theta_image'], length_px=record['length_px'],
                          width_px=record['width_px'], score=1.), self.convention, hold_px=self.hold_px)

    @torch.no_grad()
    def find_record(self, wrist_rgb_letterbox224):
        import time
        started = time.perf_counter()
        tokens = np.asarray(self.tokens_of(), np.float32)
        expected = (self.model.grid ** 2, self.model.dim)
        if tokens.shape != expected:
            raise ValueError(f'the learned finder ({self.encoder}) needs the wrist tokens {list(expected)}, '
                             f'got {tokens.shape}')
        x = torch.as_tensor(tokens, device=self.device)[None]
        ref = self.reference if self.model.config['conditional'] else None
        if getattr(self.model, 'centre_presence', False):
            r = _centre_presence_eval(self.model, x, ref, started, presence_threshold=self.presence_threshold)
            g = r['g']
            info = dict(picture='dino_tokens', found=r['found'], mask_found=g['found'], presence=r['presence'],
                        presence_threshold=self.presence_threshold,
                        presence_threshold_reason=self.presence_threshold_reason,
                        cells=g['cells'], peak=g['peak'], centre_px=list(r['centre']), word_scores={},
                        model_s=r['model_s'])
            self.timings.append(info)
            del self.timings[:-256]
            if not r['found']:
                return None, info
            record = dict(cog_px=r['centre'], theta_image=r['theta'], length_px=r['length_px'],
                          width_px=r['width_px'], score=r['presence'], finder_score=r['presence'],
                          presence=r['presence'], presence_threshold=self.presence_threshold,
                          presence_threshold_reason=self.presence_threshold_reason,
                          cells=int(g['cells']), cut_off=cut_off(r['prob']), source=SOURCE, available=True)
            return record, info
        logits = self.model(x, ref)
        prob = torch.sigmoid(logits.float())
        g = geometry(prob[0].cpu().numpy())
        presence = None
        if g['found'] and self.model.config.get('presence'):
            pooled = pool(x, patch_weights(prob, grid=self.model.grid))
            presence = float(torch.sigmoid(self.model.presence_logit(pooled, self.reference).float())[0])
        found = g['found'] and (presence is None or presence >= self.presence_threshold)
        info = dict(picture='dino_tokens', found=found, mask_found=g['found'], presence=presence,
                    presence_threshold=self.presence_threshold,
                    presence_threshold_reason=self.presence_threshold_reason,
                    cells=g['cells'], peak=g['peak'], word_scores={},
                    model_s=round(time.perf_counter() - started, 4))
        self.timings.append(info)
        del self.timings[:-256]
        if not found:
            return None, info
        record = dict(cog_px=[float(v) for v in g['centre_px']], theta_image=float(g['theta']),
                      length_px=float(g['length_px']), width_px=float(g['width_px']), score=float(g['score']),
                      finder_score=float(g['score']), presence_threshold=self.presence_threshold,
                      presence_threshold_reason=self.presence_threshold_reason,
                      cells=int(g['cells']), source=SOURCE, available=True)
        return record, info

    def clear_observation(self):
        self.last_record = self.last_policy_record = self.last_find = self.last_found = None
        self.last_place_record = None
        self.last_diagnostic_vector = np.zeros(8, np.float32)
        self.track_reset_error = None

    def describe(self):
        return dict(fields=['available', 'score', 'dx', 'dy', 'length', 'width', 'cos2theta', 'sin2theta'],
                    place=None if self.place_finder is None else dict(
                        finder=self.place_finder.describe(), view='wrist', convention=self.convention,
                        while_='the gripper holds the thing (section 17.117)', score=1.),
                    finder='learned', model=self.model_path, model_config=dict(self.model.config), encoder=self.encoder,
                    convention=self.convention, hold_px=None if self.hold_px is None else self.hold_px.tolist(),
                    score_source=self.score_source, found_probability=self.presence_threshold,
                    presence_threshold=self.presence_threshold,
                    presence_threshold_reason=self.presence_threshold_reason,
                    mask_found_probability=FOUND, found_cells=MIN_CELLS,
                    wrist_reference=self.wrist_reference, coordinate_space='letterbox224/224',
                    policy_source=SOURCE, colour_used=False, sam_used=False)


COLUMN_SOURCE = 'learned_dino_finder_column'   # the service's column fish record with the column finder (17.51)


class LearnedColumnFinder:
    """The column fish of the live grasp target (training overhaul doc section 17.51): the learned finder on the frozen
    DINO tokens of the column image of the exposure being planned on (the service's last_dino_tokens[1]), with the
    column fish reference its model file carries (scripts/train_v21_object_finder.py --column-pairs: the fish on the
    table as the column camera saw it in demonstrations 0 and 1). No SAM, no colour, no network. record() gives the
    column pick-up record fcpg/v21_place_goal.LivePlaceGoal.observe_fish takes (source COLUMN_SOURCE, centre in
    letterbox224 pixels), or a not-visible one."""

    def __init__(self, model_path, device='cpu', *, reference=None, loaded=None,
                 presence_threshold=None, presence_threshold_reason=None, second=None):
        self.device = torch.device(device)
        self.model, blob = load(model_path, self.device) if loaded is None else loaded
        # (another finder, its presence threshold): the presence score of the external camera's own finder is rarely low
        # for an object that it localizes correctly (5 of 200 scenes)
        self.second = second
        reference = blob.get('column_reference') if reference is None else reference
        if reference is None or not self.model.config['conditional']:
            raise ValueError('the column finder is a conditional finder trained with --column-pairs (section 17.51)')
        self.reference = torch.as_tensor(np.asarray(reference, np.float32), device=self.device)[None]
        self.presence_threshold = _validate_presence_threshold(
            FOUND if presence_threshold is None else presence_threshold, 'column_reference_presence_threshold'
        )
        self.presence_threshold_reason = str(
            presence_threshold_reason or (PRESENCE_FALLBACK_DEFAULT_REASON if presence_threshold is None else 'reference_file')
        )
        self.model_path = str(model_path)
        self.encoder = self.model.encoder          # record() takes this encoder's column tokens
        self.timings = []

    @torch.no_grad()
    def record(self, tokens, image_time_s=None):
        import time
        started = time.perf_counter()
        tokens = np.asarray(tokens, np.float32)
        expected = (self.model.grid ** 2, self.model.dim)
        if tokens.shape != expected:
            raise ValueError(f'the column finder ({self.encoder}) needs the column tokens {list(expected)}, '
                             f'got {tokens.shape}')
        stamp = {} if image_time_s is None else dict(image_time_s=float(image_time_s))
        base = dict(source=COLUMN_SOURCE, role='pickup', view='column', colour_used=False, sam_used=False,
                    picture_source='dino_tokens', **stamp)
        if not np.any(tokens):           # the column image was not valid for this exposure (no tokens were made)
            return dict(base, visible=False, reason='no_column_tokens')
        x = torch.as_tensor(tokens, device=self.device)[None]
        if getattr(self.model, 'centre_presence', False):
            r = _centre_presence_eval(self.model, x, self.reference, started, single_component=True,
                                      presence_threshold=self.presence_threshold)
            g = r['g']
            info = dict(cells=g['cells'], peak=g['peak'], presence=r['presence'],
                        presence_threshold=self.presence_threshold,
                        presence_threshold_reason=self.presence_threshold_reason, model_s=r['model_s'])
            self.timings.append(info)
            del self.timings[:-256]
            seen = dict(base, visible=True, cog_px=r['centre'], centroid_px=list(r['centre']),
                        axis_px=r['axis_px'], length_px=r['length_px'], width_px=r['width_px'],
                        score=r['presence'], presence_threshold=self.presence_threshold,
                        presence_threshold_reason=self.presence_threshold_reason,
                        theta_image=r['theta'], cells=int(g['cells']), finder=info)
            if r['found']:
                return seen
            agreed = self.second is not None and g['found'] and self._agrees(x, r['centre'])
            return dict(base, visible=False, reason='learned_finder_found_nothing', finder=info,
                        **(dict(confirmed=seen) if agreed else {}))
        logits = self.model(x, self.reference)
        g = geometry(torch.sigmoid(logits.float())[0].cpu().numpy(), single_component=True)
        info = dict(cells=g['cells'], peak=g['peak'], model_s=round(time.perf_counter() - started, 4))
        self.timings.append(info)
        del self.timings[:-256]
        if not g['found']:
            return dict(base, visible=False, reason='learned_finder_found_nothing', finder=info)
        centre = [float(v) for v in g['centre_px']]
        return dict(base, visible=True, cog_px=centre, centroid_px=list(centre),
                    axis_px=[float(np.cos(g['theta'])), float(np.sin(g['theta']))], length_px=float(g['length_px']),
                    width_px=float(g['width_px']), score=float(g['score']), theta_image=float(g['theta']),
                    cells=int(g['cells']), finder=info)

    def _agrees(self, x, centre):
        """Whether the second finder sees the object at the same place"""
        model, threshold = self.second
        out = model.forward_full(x, self.reference)
        there = out['centre_norm'][0].float().cpu().numpy() * float(SIDE)
        return bool(float(torch.sigmoid(out['presence_logit'].float())[0].cpu()) >= (threshold or FOUND)
                    and np.linalg.norm(there - np.asarray(centre)) <= AGREE_PX)

    def describe(self):
        return dict(finder='learned_column', model=self.model_path, model_config=dict(self.model.config),
                    encoder=self.encoder,
                    source=COLUMN_SOURCE, found_probability=self.presence_threshold,
                    presence_threshold=self.presence_threshold,
                    presence_threshold_reason=self.presence_threshold_reason,
                    mask_found_probability=FOUND, found_cells=MIN_CELLS,
                    coordinate_space='letterbox224/224', colour_used=False, sam_used=False)


BOX_SOURCE = 'learned_dino_box_finder'   # the service's drop-zone records with the box finder (section 17.57)
BOX_VIEWS = ('wrist', 'column')


class LearnedBoxFinder:
    """The box (the drop zone) in the wrist and the column image of an exposure (training overhaul doc section 17.57):
    the learned conditional finder on that exposure's own tokens of the view, with the view's box reference its model
    file carries (scripts/train_v21_object_finder.py --box-pairs: the box as the wrist and the column camera saw it in
    demonstrations 0 and 1). No SAM, no colour, no frozen-feature prototype and no hand-set similarity bar: the box is
    found where the finder's own mask has at least MIN_CELLS cells at probability FOUND, as every learned finder here.
    record(tokens, view) gives the drop-zone record the service's targets carry (the frozen-DINOv2 tracker's schema,
    fcpg/prod_v17_7_dino_targets._visible_payload / _not_visible; source BOX_SOURCE, centre in letterbox224 pixels):
    fcpg/v21_alignment_cem reads it to align shut jaws to the box, for the gripper rule's release and for
    released_over_box; the service's drop goal reads the column one."""

    def __init__(self, model_path, device='cpu', *, references=None, loaded=None,
                 presence_thresholds=None, presence_threshold_reasons=None, column_loaded=None):
        self.device = torch.device(device)
        self.model, blob = load(model_path, self.device) if loaded is None else loaded
        # column_loaded: the external camera's own finder (scripts/train_v21_external_finder.py)
        self.models = dict(wrist=self.model, column=self.model if column_loaded is None else column_loaded[0])
        if references is None:
            if not self.model.config['conditional'] or any(blob.get(f'{v}_box_reference') is None for v in BOX_VIEWS):
                raise ValueError('the box finder is a conditional finder trained with --box-pairs (section 17.57)')
            refs_map = {v: blob[f'{v}_box_reference'] for v in BOX_VIEWS}
        else:
            if not self.model.config['conditional']:
                raise ValueError('the box finder needs a conditional finder for task references')
            refs_map = {}
            for v in BOX_VIEWS:
                val = references.get(f'{v}_box_reference', references.get(v))
                if val is None:
                    raise ValueError(f'task box references missing {v!r}')
                refs_map[v] = val
        self.references = {v: torch.as_tensor(np.asarray(refs_map[v], np.float32),
                                               device=self.device)[None] for v in BOX_VIEWS}
        self.presence_thresholds = {}
        self.presence_threshold_reasons = {}
        for v in BOX_VIEWS:
            k_full = f'{v}_box_reference'
            raw_t = None if presence_thresholds is None else presence_thresholds.get(k_full, presence_thresholds.get(v))
            raw_r = (None if presence_threshold_reasons is None
                     else presence_threshold_reasons.get(k_full, presence_threshold_reasons.get(v)))
            self.presence_thresholds[v] = _validate_presence_threshold(
                FOUND if raw_t is None else raw_t, f'{k_full}_presence_threshold'
            )
            self.presence_threshold_reasons[v] = str(
                raw_r or (PRESENCE_FALLBACK_DEFAULT_REASON if raw_t is None else 'reference_file')
            )
        self.model_path = str(model_path)
        self.encoder = self.model.encoder          # record() takes this encoder's tokens
        self.timings = []
        self.last_prob = {}                        # view -> the last map record() made (section 17.118: the box solid)

    @torch.no_grad()
    def record(self, tokens, view, image_time_s=None):
        import time
        if view not in BOX_VIEWS:
            raise ValueError(f'unknown view {view!r}')
        started = time.perf_counter()
        tokens = np.asarray(tokens, np.float32)
        expected = (self.model.grid ** 2, self.model.dim)
        if tokens.shape != expected:
            raise ValueError(f'the box finder ({self.encoder}) needs the {view} tokens {list(expected)}, '
                             f'got {tokens.shape}')
        stamp = {} if image_time_s is None else dict(image_time_s=float(image_time_s))
        base = dict(role='drop_zone', view=view, source=BOX_SOURCE, separation=0., colour_used=False, sam_used=False,
                    picture_source='dino_tokens', **stamp)
        empty = dict(visible=False, centroid_px=None, axis_px=None, width_px=None, length_px=None, score=-1.)
        if not np.any(tokens):           # the image was not valid for this exposure (no tokens were made)
            self.last_prob.pop(view, None)
            return dict(base, **empty, reason=f'no_{view}_tokens')
        x = torch.as_tensor(tokens, device=self.device)[None]
        if getattr(self.model, 'centre_presence', False):
            thr_v = self.presence_thresholds[view]
            rsn_v = self.presence_threshold_reasons[view]
            r = _centre_presence_eval(self.models[view], x, self.references[view], started, presence_threshold=thr_v)
            self.last_prob[view] = r['prob']
            g = r['g']
            info = dict(cells=g['cells'], peak=g['peak'], presence=r['presence'],
                        presence_threshold=thr_v, presence_threshold_reason=rsn_v, model_s=r['model_s'])
            self.timings.append(info)
            del self.timings[:-256]
            if not r['found']:
                return dict(base, **empty, reason='learned_box_finder_found_nothing', finder=info)
            return dict(base, visible=True, cog_px=r['centre'], centroid_px=list(r['centre']),
                        axis_px=r['axis_px'], length_px=r['length_px'], width_px=r['width_px'],
                        score=r['presence'], presence_threshold=thr_v, presence_threshold_reason=rsn_v,
                        theta_image=r['theta'], cells=int(g['cells']), finder=info)
        logits = self.models[view](x, self.references[view])
        prob = torch.sigmoid(logits.float())[0].cpu().numpy()
        self.last_prob[view] = prob
        g = geometry(prob)
        info = dict(cells=g['cells'], peak=g['peak'], model_s=round(time.perf_counter() - started, 4))
        self.timings.append(info)
        del self.timings[:-256]
        if not g['found']:
            return dict(base, **empty, reason='learned_box_finder_found_nothing', finder=info)
        centre = [float(v) for v in g['centre_px']]
        return dict(base, visible=True, cog_px=centre, centroid_px=list(centre),
                    axis_px=[float(np.cos(g['theta'])), float(np.sin(g['theta']))], length_px=float(g['length_px']),
                    width_px=float(g['width_px']), score=float(g['score']), theta_image=float(g['theta']),
                    cells=int(g['cells']), finder=info)

    def describe(self):
        return dict(finder='learned_box', model=self.model_path, model_config=dict(self.model.config),
                    encoder=self.encoder, views=list(BOX_VIEWS), source=BOX_SOURCE,
                    presence_thresholds=dict(self.presence_thresholds),
                    presence_threshold_reasons=dict(self.presence_threshold_reasons),
                    mask_found_probability=FOUND, found_cells=MIN_CELLS,
                    coordinate_space='letterbox224/224', colour_used=False, sam_used=False)
