"""Find connected drawing regions in a logo without quantizing its gradients."""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


_EIGHT = ndi.generate_binary_structure(2, 2)
# Peak edge response, weak edge response, minimum core area (source pixels).
_SETTINGS = {
    "simple": (13.0, 6.5, 7),
    "normal": (8.5, 4.0, 4),
    "fine": (5.0, 2.5, 2),
}


def _visible_support(alpha):
    """Use the local peak so a separate translucent mark survives thresholding."""
    peak = int(alpha.max())
    if peak == 0:
        return np.zeros(alpha.shape, dtype=bool)
    fringe_floor = max(1, int(np.ceil(peak * 0.035)))
    islands, count = ndi.label(alpha >= fringe_floor, _EIGHT)
    maxima = np.zeros(count + 1, dtype=np.uint8)
    np.maximum.at(maxima, islands, alpha)
    # Subpixel remnants can float next to an antialiased silhouette. Drop a
    # faint disconnected island only when its entire combined opacity is
    # less than one opaque pixel; tiny, fully coloured accents remain.
    mass = np.bincount(islands.ravel(), weights=alpha.ravel(), minlength=count+1)
    real = (maxima >= peak * .1) | (mass >= peak)
    return (islands != 0) & real[islands] & (alpha >= np.maximum(1, maxima[islands] * .48))


def _edge_strength(image, sigma):
    # Looking at every channel catches equal-luminance colour transitions.
    strength = np.zeros(image.shape[:2], dtype=np.float32)
    for channel in image.transpose(2, 0, 1):
        smooth = ndi.gaussian_filter(channel, sigma, mode="nearest")
        dx = ndi.sobel(smooth, axis=1, mode="nearest") * .125
        dy = ndi.sobel(smooth, axis=0, mode="nearest") * .125
        np.maximum(strength, np.hypot(dx, dy), out=strength)
    return strength


def _thin_strokes(image, candidates, contrast):
    """Recover the interiors of thin marks covered by both edge responses."""
    # A thin stroke has a foreground pixel flanked by two similar backgrounds.
    # The midpoint of an ordinary antialiased edge has opposite differences.
    h, w = candidates.shape
    padded = np.pad(image, ((3, 3), (3, 3), (0, 0)), mode="edge")
    ridges = np.zeros_like(candidates)
    for dy, dx in ((0, 2), (2, 0), (2, 2), (2, -2), (0, 3), (3, 0)):
        a = image - padded[3+dy:3+dy+h, 3+dx:3+dx+w]
        b = image - padded[3-dy:3-dy+h, 3-dx:3-dx+w]
        # Project onto their common direction. A steep monotonic gradient
        # fails the sign test even if the contrast itself is substantial.
        aa = np.einsum("ijk,ijk->ij", a, a)
        bb = np.einsum("ijk,ijk->ij", b, b)
        ab = np.einsum("ijk,ijk->ij", a, b)
        ridges |= (np.minimum(aa, bb) > contrast**2) & (ab > .70*np.sqrt(aa*bb))
    return ridges & candidates


def _label_island(color, mask, settings):
    high, low, min_area = settings
    if np.count_nonzero(mask) < 2 * min_area:
        return mask.astype(np.int32), 1
    # Under transparent pixels the RGB data can contain arbitrary colours.
    # Extend visible colours across the edge before looking for colour jumps.
    if not mask.all():
        nearest = ndi.distance_transform_edt(
            ~mask, return_distances=False, return_indices=True)
        color = color[tuple(nearest)]
    # Flat brand artwork often separates two closely related solid inks.
    # Lower the edge threshold only when dominant exact colours account for
    # most of the visible samples. A textured gradient keeps its noise margin.
    stride = max(1, int(np.sqrt(mask.sum() / 4096)))
    palette_sample = color[::stride, ::stride][mask[::stride, ::stride]]
    if len(palette_sample) >= 32:
        _, frequency = np.unique(palette_sample, axis=0, return_counts=True)
        top = np.sort(frequency)[-8:]
        if top.sum() >= .90 * len(palette_sample):
            high = max(2.0, .40 * high)
            low = max(1.0, .45 * low)
    color = color.astype(np.float32)
    fine = _edge_strength(color, .65)
    coarse = _edge_strength(color, 2.15)
    # A step edge weakens rapidly with scale. A locally smooth ramp has
    # nearly the same slope at both scales and remains one paint region.
    strong = (fine > high) & (fine > 1.20*coarse + 1)
    weak = mask & (fine > low) & (fine > .68*coarse)
    barrier = ndi.binary_propagation(strong & weak, mask=weak)
    if not barrier.any():
        return mask.astype(np.int32), 1

    core = mask & ~barrier
    core |= _thin_strokes(color, barrier, max(28, high*4))
    components, n = ndi.label(core, _EIGHT)
    if not n:
        return mask.astype(np.int32), 1
    sizes = np.bincount(components.ravel(), minlength=n+1)
    keep = sizes >= min_area
    keep[0] = False
    if keep.sum() < 2:
        return mask.astype(np.int32), 1
    remap = np.zeros(n+1, dtype=np.int32)
    remap[keep] = np.arange(1, keep.sum()+1)
    seeds = remap[components]
    # Assign each edge pixel to a nearby solid interior. Colour matters here:
    # position alone would thicken a one-pixel stroke to the width of its
    # entire edge response. Restrict the search to the boundary of the seeds.
    pending = mask & (seeds == 0)
    rim = (seeds != 0) & ndi.binary_dilation(pending, structure=_EIGHT)

    def features(pixels):
        y, x = np.nonzero(pixels)
        return np.column_stack((y, x, color[pixels] / 16.0))

    labels = seeds.copy()
    if pending.any():
        tree = cKDTree(features(rim))
        _, idx = tree.query(features(pending))
        labels[pending] = seeds[rim][idx]
    return labels, int(keep.sum())


def segment_regions(rgb, alpha, detail="normal"):
    """Return an int32 label image. Zero is exterior, positive IDs are regions.

    Inputs are straight (unpremultiplied) uint8 RGB and a uint8 alpha plane.
    The detail level is "simple", "normal", or "fine". Locally soft alpha
    is interpreted at about half its island's peak. Supply a prepared binary
    coverage mask when a translucent effect must share an opaque silhouette.
    """
    rgb, alpha = np.asarray(rgb), np.asarray(alpha)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or alpha.shape != rgb.shape[:2]:
        raise ValueError("Expected RGB H×W×3 and alpha H×W with matching dimensions.")
    if rgb.dtype != np.uint8 or alpha.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB and alpha.")
    if detail not in _SETTINGS:
        raise ValueError("detail must be simple, normal, or fine")
    output = np.zeros(alpha.shape, dtype=np.int32)
    if not alpha.size:
        return output
    silhouettes, count = ndi.label(_visible_support(alpha), _EIGHT)
    offset = 0
    for island, bounds in enumerate(ndi.find_objects(silhouettes, count), 1):
        local = silhouettes[bounds] == island
        labels, groups = _label_island(rgb[bounds], local, _SETTINGS[detail])
        target = output[bounds]
        target[local] = labels[local] + offset
        offset += groups
    return output
