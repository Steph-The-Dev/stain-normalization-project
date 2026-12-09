"""
stainlib – color and shift tools for the stain-normalization experiments.

Contains only NumPy/scikit-image/scikit-learn code (no PyTorch):
  * Macenko normalization with separate fit (per slide) and application (per patch)
  * HED color augmentation and controlled HED shifts for robustness tests
  * Color statistics and shift metrics (MMD, Fréchet distance, origin predictability)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg
from skimage.color import hed2rgb, rgb2hed, rgb2lab

# --------------------------------------------------------------------------------------
# Macenko
# --------------------------------------------------------------------------------------

# Reference values from Macenko's original code (also used in torchstain). In the experiment
# they are replaced by a reference estimated from the training data.
HE_REF_DEFAULT = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
MAXC_REF_DEFAULT = np.array([1.9705, 1.0308])


@dataclass
class StainParams:
    """Estimated stain matrix (columns: H, E) and 99th percentile of the concentrations."""

    HE: np.ndarray  # 3 x 2
    maxC: np.ndarray  # 2

    def angles_deg(self) -> np.ndarray:
        """Angle of the H and E vectors to the diagonal (1,1,1)/sqrt(3) in degrees – compact description for plots."""
        d = np.ones(3) / np.sqrt(3)
        cos = np.clip(self.HE.T @ d, -1, 1)
        return np.degrees(np.arccos(cos))


REFERENCE_DEFAULT = StainParams(HE_REF_DEFAULT, MAXC_REF_DEFAULT)


def _to_od(img: np.ndarray, Io: float) -> np.ndarray:
    I = img.reshape(-1, 3).astype(np.float64)
    return -np.log((I + 1.0) / Io)


def macenko_fit(img: np.ndarray, Io: float = 240, alpha: float = 1, beta: float = 0.15,
                min_pixels: int = 200, min_angle_deg: float = 5.0,
                dark_thresh: float | None = None) -> StainParams:
    """Estimates stain matrix and intensity from one image (or a mosaic of many patches).

    img: uint8 RGB array of any shape (..., 3).
    dark_thresh: pixels whose brightest channel is below this value (almost black: scan edge, ink,
        folds) are ignored for the estimate. None = original Macenko without this filter.
        Background: black lies on the gray diagonal in OD space (OD ≈ ln 240 in all channels)
        and pulls the hematoxylin vector towards it; the H intensity then ends up at √3·ln 240 ≈ 9.49.
    Raises ValueError if there are too few tissue pixels or the two
    stain vectors are less than min_angle_deg apart.
    """
    OD = _to_od(img, Io)
    if dark_thresh is not None:
        OD = OD[img.reshape(-1, 3).max(axis=1) >= dark_thresh]
    ODhat = OD[~np.any(OD < beta, axis=1)]
    if ODhat.shape[0] < min_pixels:
        raise ValueError(f"too few tissue pixels ({ODhat.shape[0]})")

    _, eig = np.linalg.eigh(np.cov(ODhat.T))
    plane = eig[:, 1:3].copy()  # the two largest eigenvectors (eigh sorts ascending)
    # Fix the sign so the pixel fan lies around phi ~ 0 (no jump at ±pi)
    for j in range(2):
        if plane[0, j] < 0:
            plane[:, j] *= -1

    t = ODhat @ plane
    phi = np.arctan2(t[:, 1], t[:, 0])
    lo, hi = np.percentile(phi, [alpha, 100 - alpha])
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])

    # Hematoxylin absorbs red more strongly -> larger first component
    HE = np.stack([v1, v2], axis=1) if v1[0] > v2[0] else np.stack([v2, v1], axis=1)
    HE = HE / np.linalg.norm(HE, axis=0, keepdims=True)

    # Plausibility: nearly parallel vectors mean only one stain was captured
    # (e.g. pure stroma, or eosin pixels removed by the background filter)
    if HE[:, 0] @ HE[:, 1] > np.cos(np.radians(min_angle_deg)):
        raise ValueError("stain vectors not separable (only one stain detected)")

    C = np.linalg.pinv(HE) @ OD.T
    maxC = np.percentile(C, 99, axis=1)
    if np.any(maxC <= 1e-6):
        raise ValueError("degenerate concentrations")
    return StainParams(HE, maxC)


def macenko_apply(img: np.ndarray, src: StainParams, ref: StainParams = REFERENCE_DEFAULT,
                  Io: float = 240) -> np.ndarray:
    """Normalizes an image to the reference using already estimated source parameters."""
    shape = img.shape
    OD = _to_od(img, Io)
    C = np.linalg.pinv(src.HE) @ OD.T
    C *= (ref.maxC / src.maxC)[:, None]
    out = Io * np.exp(-ref.HE @ C)
    return np.clip(out, 0, 255).T.reshape(shape).astype(np.uint8)


def macenko_normalize(img: np.ndarray, ref: StainParams = REFERENCE_DEFAULT, **kw) -> np.ndarray:
    """Fit and apply in one step (per image). With too little tissue: image unchanged."""
    try:
        return macenko_apply(img, macenko_fit(img, **kw), ref)
    except (ValueError, np.linalg.LinAlgError):
        return img


def mosaic(patches: list[np.ndarray]) -> np.ndarray:
    """Stacks equally sized patches vertically – sufficient for estimating the color statistics."""
    return np.concatenate([np.asarray(p)[..., :3] for p in patches], axis=0)


# --------------------------------------------------------------------------------------
# HED augmentation and controlled shifts
# --------------------------------------------------------------------------------------

def _hed(img: np.ndarray) -> np.ndarray:
    return rgb2hed(img.astype(np.float64) / 255.0)


def _rgb(hed: np.ndarray) -> np.ndarray:
    return (np.clip(hed2rgb(hed), 0, 1) * 255).round().astype(np.uint8)


def hed_jitter(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Random stain variant after Tellez et al.: s' = alpha*s + beta per HED channel.

    alpha ~ U(1-sigma, 1+sigma). beta ~ U(-sigma, sigma) * std(s) – the additive part is
    scaled relative to the channel's spread, so that sigma stays interpretable independently
    of the scaling of the HED space.
    """
    if sigma <= 0:
        return img
    hed = _hed(img)
    std = hed.reshape(-1, 3).std(axis=0) + 1e-8
    alpha = rng.uniform(1 - sigma, 1 + sigma, size=3)
    beta = rng.uniform(-sigma, sigma, size=3) * std
    return _rgb(hed * alpha + beta)


def hed_scale(img: np.ndarray, h_factor: float = 1.0, e_factor: float = 1.0) -> np.ndarray:
    """Deterministic change of staining intensity: scale H and E concentration."""
    if h_factor == 1.0 and e_factor == 1.0:
        return img
    hed = _hed(img)
    hed[..., 0] *= h_factor
    hed[..., 1] *= e_factor
    return _rgb(hed)


class HEDShift:
    """Test-time shift with a fixed seed – all models see exactly the same images.

    per='slide': all patches of a slide get the same shift (like a different lab
    or a different staining run). per='image': each tile gets its own.
    """

    def __init__(self, sigma: float, seed: int = 0, per: str = "slide"):
        self.sigma, self.seed, self.per = sigma, seed, per

    def __call__(self, img: np.ndarray, idx: int, slide: int | None = None) -> np.ndarray:
        key = slide if (self.per == "slide" and slide is not None) else idx
        rng = np.random.default_rng(self.seed * 1_000_003 + int(key))
        alpha = rng.uniform(1 - self.sigma, 1 + self.sigma, size=3)
        u = rng.uniform(-self.sigma, self.sigma, size=3)
        if self.sigma <= 0:
            return img
        hed = _hed(img)
        std = hed.reshape(-1, 3).std(axis=0) + 1e-8
        return _rgb(hed * alpha + u * std)

    def __repr__(self) -> str:
        return f"HEDShift(sigma={self.sigma}, per={self.per})"


class HEDScaleShift:
    """Test-time shift: scale H and E by fixed factors (the same for all images)."""

    def __init__(self, h_factor: float, e_factor: float):
        self.h, self.e = h_factor, e_factor

    def __call__(self, img: np.ndarray, idx: int = 0, slide: int | None = None) -> np.ndarray:
        return hed_scale(img, self.h, self.e)

    def __repr__(self) -> str:
        return f"HEDScaleShift(h={self.h}, e={self.e})"


# --------------------------------------------------------------------------------------
# Color statistics and shift metrics
# --------------------------------------------------------------------------------------

def tissue_mask(img: np.ndarray, Io: float = 240, beta: float = 0.15) -> np.ndarray:
    """True for tissue pixels: mean OD across channels >= beta.

    (Macenko itself is stricter and discards every pixel with any channel below beta; for
    color statistics that would under-represent eosin-rich stroma.)"""
    OD = _to_od(img, Io).reshape(img.shape)
    return OD.mean(axis=-1) >= beta


def lab_stats(img: np.ndarray) -> dict:
    """Mean and spread of L*, a*, b* over tissue pixels (fallback: all pixels)."""
    lab = rgb2lab(img)
    m = tissue_mask(img)
    px = lab[m] if m.sum() >= 50 else lab.reshape(-1, 3)
    mu, sd = px.mean(axis=0), px.std(axis=0)
    return {"L_mean": float(mu[0]), "a_mean": float(mu[1]), "b_mean": float(mu[2]),
            "L_std": float(sd[0]), "a_std": float(sd[1]), "b_std": float(sd[2]),
            "tissue_frac": float(m.mean())}


def _median_gamma(X: np.ndarray, Y: np.ndarray, rng: np.random.Generator, n: int = 500) -> float:
    Z = np.concatenate([X, Y])
    Z = Z[rng.choice(len(Z), size=min(n, len(Z)), replace=False)]
    d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    med = np.median(d2[np.triu_indices_from(d2, k=1)])
    return 1.0 / max(med, 1e-12)


def mmd_rbf(X: np.ndarray, Y: np.ndarray, gamma: float | None = None, seed: int = 0) -> float:
    """Maximum Mean Discrepancy (biased estimate, RBF kernel, median heuristic).
    0 = same distribution; larger = more strongly shifted."""
    rng = np.random.default_rng(seed)
    if gamma is None:
        gamma = _median_gamma(X, Y, rng)

    def k(A, B):
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.exp(-gamma * np.maximum(d2, 0))

    return float(k(X, X).mean() + k(Y, Y).mean() - 2 * k(X, Y).mean())


def frechet_distance(X: np.ndarray, Y: np.ndarray) -> float:
    """Fréchet distance between two Gaussian approximations (like FID, but on arbitrary features)."""
    mu1, mu2 = X.mean(0), Y.mean(0)
    s1, s2 = np.cov(X, rowvar=False), np.cov(Y, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if isinstance(covmean, tuple):  # older SciPy versions
        covmean = covmean[0]
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def pairwise_matrix(groups: dict, fn) -> tuple[list, np.ndarray]:
    """Symmetric distance matrix fn(X_a, X_b) for all pairs of groups."""
    keys = sorted(groups)
    M = np.zeros((len(keys), len(keys)))
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            M[a, b] = M[b, a] = fn(groups[keys[a]], groups[keys[b]])
    return keys, M


def origin_predictability(features: np.ndarray, labels: np.ndarray, folds: int = 5,
                          seed: int = 0) -> dict:
    """How well can the origin (e.g. hospital) be predicted from the features?

    Balanced accuracy of a logistic regression (cross-validation).
    Chance level = 1 / number of groups. Clearly above = strong batch effect.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    scores = cross_val_score(clf, features, labels, cv=cv, scoring="balanced_accuracy")
    return {"balanced_accuracy": float(scores.mean()), "std": float(scores.std()),
            "chance": 1.0 / len(np.unique(labels))}
