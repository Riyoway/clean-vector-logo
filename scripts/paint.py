"""Fit clean, editable SVG paint to the visible samples of a traced region."""

from copy import deepcopy
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.linalg import solve


def _element(parent, name, **attrs):
    namespace = parent.tag.rpartition("}")[0]
    tag = namespace + "}" + name if namespace else name
    return ET.SubElement(parent, tag, attrs)


def _number(value):
    result = f"{float(value):.5f}".rstrip("0").rstrip(".")
    return "0" if result in ("", "-0") else result


def _color(value):
    return "#{:02x}{:02x}{:02x}".format(*np.clip(np.rint(value), 0, 255).astype(int))


def _resize(array, size):
    return np.asarray(Image.fromarray(array.astype(np.float32)).resize(size, Image.Resampling.BOX))


def _material(rgb, visible):
    """Area-sample only this material, including near cutouts and alpha edges."""
    height, width = visible.shape
    scale = min(1, 320 / max(height, width))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    interior = ndi.binary_erosion(visible, iterations=1)
    if interior.sum() < .55 * visible.sum():
        interior = visible
    cover = _resize(interior, size)
    valid = cover > .32
    if not valid.any():
        valid = cover > 0
    safe_cover = np.maximum(cover, 1e-8)
    field = np.stack([_resize(rgb[..., i] * interior, size) / safe_cover for i in range(3)], axis=-1)
    indices = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    field = field[tuple(indices)]
    if min(size) >= 3:
        field = ndi.median_filter(field, size=(3, 3, 1), mode="nearest")

    # Broad smoothing removes texture; averaging along coherent narrow reflections
    # keeps actual highlights and shadows on the edges of raised logo elements.
    sigma = max(.8, min(5., min(size) / 57))
    def smooth(sy, sx):
        return ndi.gaussian_filter(field, (sy, sx, 0), mode="nearest")
    broad = smooth(sigma, sigma)
    horizontal = smooth(.75, sigma)
    vertical = smooth(sigma, .75)
    delta_y = np.max(np.abs(horizontal - broad), axis=2)
    delta_x = np.max(np.abs(vertical - broad), axis=2)
    coherent = np.maximum(delta_x, delta_y)
    edge_weight = np.clip((coherent - 1.2) / 6, 0, 1)[..., None]
    fine = np.where((delta_y > delta_x)[..., None], horizontal, vertical)
    field = broad + edge_weight * (fine - broad)
    depth = ndi.distance_transform_edt(~valid)
    if depth.max() > 5:
        # Extend across occluded areas without imprinting nearest-neighbour seams.
        weight = np.clip(depth / 11, 0, 1)[..., None]
        field += weight * (ndi.gaussian_filter(field, (6, 6, 0), mode="nearest") - field)
    return field, valid


def _knots(position, values, tolerance=1., limit=32):
    """Simplify a continuous RGB curve by its largest RGB interpolation errors."""
    if len(position) < 3:
        return np.arange(len(position))
    indices = [0, len(position)-1]
    while len(indices) < limit:
        largest = tolerance
        split = None
        for start, end in zip(indices[:-1], indices[1:]):
            if end <= start + 1:
                continue
            fraction = (position[start+1:end]-position[start])/(position[end]-position[start])
            approx = values[start]+fraction[:, None]*(values[end]-values[start])
            errors = np.max(abs(values[start+1:end]-approx), axis=1)
            local = int(np.argmax(errors))
            if errors[local] > largest:
                split, largest = start+1+local, errors[local]
        if split is None:
            break
        indices.append(split)
        indices.sort()
    return np.asarray(indices)


def _stops(gradient, position, values):
    for i in _knots(position, values):
        _element(gradient, "stop", offset=_number(position[i]), **{"stop-color": _color(values[i])})


def _profile(t, colors, bins=33):
    """Fit a regularized piecewise-linear color profile to projected samples."""
    u = np.clip(t, 0., 1.) * (bins-1)
    left = np.minimum(u.astype(int), bins-2)
    f = u-left
    weight = np.bincount(left, (1-f)**2, minlength=bins)
    weight += np.bincount(left+1, f*f, minlength=bins)
    cross = np.bincount(left, f*(1-f), minlength=bins)[:-1]
    matrix = np.diag(weight) + np.diag(cross, 1) + np.diag(cross, -1)
    # The penalty bridges unsampled portions of a profile, such as a hidden center.
    second = np.diff(np.eye(bins), 2, axis=0)
    matrix += max(.025, len(t)*.000012) * (second.T @ second) + np.eye(bins)*1e-8
    rhs = np.stack([np.bincount(left, (1-f)*c, minlength=bins) +
                    np.bincount(left+1, f*c, minlength=bins) for c in colors.T], axis=1)
    samples = solve(matrix, rhs, assume_a="pos").clip(0, 255)
    approx = (1-f)[:, None]*samples[left] + f[:, None]*samples[left+1]
    return samples, _error(approx - colors)


def _error(residual):
    # A narrow high-contrast highlight should survive even on a large base.
    by_pixel = np.max(np.abs(residual), axis=1)
    return float(np.sqrt(np.mean(residual**2)) + .22*np.quantile(by_pixel, .988))


def _models(field, valid):
    height, width = valid.shape
    ys, xs = np.nonzero(valid)
    # Deterministic stratified sampling bounds the cost of fitted paint.
    stride = max(1, int(np.ceil(len(xs) / 15000)))
    ys, xs = ys[::stride], xs[::stride]
    x, y = xs / max(width-1, 1), ys / max(height-1, 1)
    colors = field[ys, xs].astype(float)
    solid = np.median(colors, axis=0)
    best = (_error(colors-solid), "solid", solid, None)
    if best[0] < 2.6 or len(colors) < 5:
        return best
    gx = (np.gradient(field, axis=1) * (width-1))[ys, xs] if width>1 else np.zeros_like(colors)
    gy = (np.gradient(field, axis=0) * (height-1))[ys, xs] if height>1 else np.zeros_like(colors)
    dx, dy = gx.ravel(), gy.ravel()
    tensor = [[dx @ dx, dx @ dy], [dx @ dy, dy @ dy]]
    direction = np.linalg.eigh(tensor)[1][:, -1]
    for nx, ny in [direction, (0., 1.), (1., 0.)]:
        t = nx*x+ny*y
        low, high = t.min(), t.max()
        if high-low < 1e-6:
            continue
        profile, score = _profile((t-low)/(high-low), colors)
        if score < best[0]:
            best = score, "linear", profile, (nx*low, ny*low, nx*high, ny*high)
    if best[0] < 2.4:
        return best

    # For an elliptical radial field, its normals point toward one shared
    # center after an axis rescale. Estimate that center and ellipse ratio.
    rx, ry = np.repeat(x,3), np.repeat(y,3)
    multiplies = np.column_stack((dy, ry*dx, dx))
    cx, ratio, intercept = np.linalg.lstsq(multiplies, rx*dy, rcond=1e-5)[0]
    centers = [(.5, .5, 1.)]
    if .025 < ratio < 40:
        cy = -intercept/ratio
        if -1.5 < cx < 2.5 and -1.5 < cy < 2.5:
            centers.append((cx, cy, ratio))
    for cx, cy, ratio in centers:
        r = np.sqrt((x-cx)**2 + ratio*(y-cy)**2)
        radius = r.max()
        if radius < 1e-6:
            continue
        profile, score = _profile(r/radius, colors)
        if score < best[0]:
            best = score, "radial", profile, (cx, cy, radius, radius/np.sqrt(ratio))
    return best


def _put_geometry(parent, geometry, fill):
    copy = deepcopy(geometry)
    copy.set("fill", fill)
    parent.append(copy)


def _uniform_interior(field, valid):
    """Identify a nearly solid material even when its antialiased rim varies."""
    depth = ndi.distance_transform_edt(np.pad(valid, 1))[1:-1, 1:-1]
    margin = min(8., max(2.5, .12 * depth.max() + 1.9))
    inner = valid & (depth > margin)
    if inner.sum() < max(32, .30 * valid.sum()):
        return None
    pixels = field[inner]
    center = np.median(pixels, axis=0)
    deviations = np.max(np.abs(pixels - center), axis=1)
    typical, tail = np.quantile(deviations, [.9, .985])
    if typical > 3.3 or tail > 6.0:
        return None
    # A localized, high-contrast reflection is a design feature even if the
    # vast majority of the material is solid. Preserve spatially coherent ones.
    difference = np.max(np.abs(field - center), axis=2)
    strong = (difference > 20) & valid
    labels, count = ndi.label(strong)
    if count and np.bincount(labels[strong]).max() > max(9, .004 * valid.sum()):
        return None
    # Preserve low-contrast but systematic color changes across the interior.
    ys, xs = np.nonzero(inner)
    xmid, ymid = np.median(xs), np.median(ys)
    quadrants = (xs > xmid).astype(int) + 2 * (ys > ymid)
    centers = [np.median(pixels[quadrants == i], axis=0) for i in range(4)
               if np.count_nonzero(quadrants == i) >= 8]
    if centers and np.ptp(centers, axis=0).max() > 4.7:
        return None
    return center


def _paint_uniform(parent, defs, geometry, raw, visible, center, prefix):
    """Retain a consistent edge light as an editable inner stroke."""
    depth = ndi.distance_transform_edt(np.pad(visible, 1))[1:-1, 1:-1]
    unit = float(np.clip(min(visible.shape) / 125., 1., 6.))
    ring = (depth > 1.2 * unit) & (depth <= 2.35 * unit)
    if ring.sum() >= 15:
        samples = raw[ring, :3].astype(float) - center
        luma = samples @ np.array([.2126, .7152, .0722])
        delta = np.clip(np.median(samples, axis=0), -9, 12)
        if np.median(luma) >= 2.5 and np.mean(luma > 0) >= .62:
            clip_id = prefix + "-rim"
            clip = _element(defs, "clipPath", id=clip_id, clipPathUnits="userSpaceOnUse")
            outline = deepcopy(geometry)
            for part in outline.iter():
                part.attrib.pop("id", None)
                if "fill-rule" in part.attrib:
                    part.set("clip-rule", part.get("fill-rule"))
            clip.append(outline)
            group = _element(parent, "g", **{"clip-path": f"url(#{clip_id})"})
            shape = deepcopy(geometry)
            shape.set("fill", _color(center))
            shape.set("stroke", _color(center + delta))
            shape.set("stroke-width", _number(2.5 * unit))
            shape.set("stroke-linejoin", "round")
            group.append(shape)
            return "rim"
    _put_geometry(parent, geometry, _color(center))
    return "solid"


def _columns(field, visible, limit=20):
    """Spend column stops on curved light transitions within the visible shape."""
    width = field.shape[1]
    if width < 3:
        return list(range(width))
    cols = [0, width-1]
    while len(cols) < min(limit, width):
        largest, split = 1.25, None
        for left, right in zip(cols[:-1], cols[1:]):
            if right <= left+1:
                continue
            w = np.arange(1,right-left)[None,:,None] / (right-left)
            interpolated = field[:,left:left+1]+(field[:,right:right+1]-field[:,left:left+1])*w
            error = np.max(abs(interpolated-field[:,left+1:right]),axis=2)*visible[:,left+1:right]
            score = np.sqrt(np.mean(error**2,axis=0)) + .32*np.max(error,axis=0)
            i = int(np.argmax(score))
            if score[i] > largest:
                largest, split = score[i], left+1+i
        if split is None:
            break
        cols.append(split)
        cols.sort()
    return cols


def _paint_field(parent, defs, geom, field, valid, prefix, transform, box, canvas):
    x0, y0, w, h = box
    height, width = valid.shape
    cols = _columns(field, valid)
    stops = np.linspace(0., 1., height) if height > 1 else np.array([0.])
    clip = _element(defs, "clipPath", id=prefix+"-clip")
    shape = deepcopy(geom)
    for part in shape.iter():
        part.attrib.pop("id", None)
        if "fill-rule" in part.attrib:
            part.set("clip-rule", part.get("fill-rule"))
    clip.append(shape)
    group = _element(parent, "g", **{"clip-path": f"url(#{prefix}-clip)"})
    blend = _element(defs, "linearGradient", id=prefix+"-blend")
    _element(blend, "stop", **{"stop-color":"#fff", "stop-opacity":"0"})
    _element(blend, "stop", offset="1", **{"stop-color":"#fff"})
    mask = _element(defs, "mask", id=prefix+"-mask", x="0", y="0", width="1", height="1",
                    maskContentUnits="objectBoundingBox", maskUnits="objectBoundingBox")
    _element(mask, "rect", width="1", height="1", fill=f"url(#{prefix}-blend)")
    # Extend to the canvas so occluded parts of a fitted shape stay painted when
    # foreground marks are edited. The clip defines the actual painted bounds.
    max_y, max_x = canvas
    min_x, min_y = 0, 0
    previous = None
    for col in cols:
        ref = f"{prefix}-c{col}"
        gradient = _element(defs, "linearGradient", id=ref, x1="0", x2="0", y1="0", y2="1",
                            gradientUnits="userSpaceOnUse", gradientTransform=transform)
        _stops(gradient, stops, field[:,col])
        position = x0 + .5*w/width + col*w/width
        def rect(start, end, **attrs):
            _element(group, "rect", x=_number(start), y=_number(min_y), width=_number(end-start),
                     height=_number(max_y-min_y), fill=f"url(#{ref})", **attrs)
        if previous is None:
            rect(min_x, max_x)
        else:
            rect(position, max_x)
            rect(previous, position, mask=f"url(#{prefix}-mask)")
        previous = position


def paint_region(parent, defs, geometry, rgb, visible, prefix):
    """Append SVG paint for a region in original canvas coordinates; return its mode.

    rgb contains unassociated 0–255 channels. visible is a binary mask of samples
    belonging to this material, excluding foreground layers and transparent pixels.
    geometry is an unattached, unpainted SVG shape and can extend below overlaid marks.
    """
    visible = np.asarray(visible, dtype=bool)
    ys, xs = np.nonzero(visible)
    if not len(xs):
        return "empty"
    x0, x1, y0, y1 = int(xs.min()), int(xs.max())+1, int(ys.min()), int(ys.max())+1
    crop = np.s_[y0:y1, x0:x1]
    field, valid = _material(np.asarray(rgb)[crop][..., :3], visible[crop])
    score, kind, values, params = _models(field, valid)
    if kind != "solid" or score > 2.6:
        center = _uniform_interior(field, valid)
        if center is not None:
            return _paint_uniform(parent, defs, geometry, np.asarray(rgb)[crop],
                                  visible[crop], center, prefix)
    h, w = y1-y0, x1-x0
    fh, fw = valid.shape
    # Resized pixel centers correspond to half-integer coordinates in the SVG.
    sx, sy = w*max(1, fw-1)/fw, h*max(1, fh-1)/fh
    tx, ty = x0+.5*w/fw, y0+.5*h/fh
    transform = "matrix("+" ".join(map(_number, (sx,0,0,sy,tx,ty)))+")"
    if score > 3.9 and min(fw, fh) > 2:
        _paint_field(parent, defs, geometry, field, valid, prefix, transform, (x0, y0, w, h), visible.shape)
        return "field"
    if kind == "solid":
        _put_geometry(parent, geometry, _color(values))
        return kind
    if kind == "linear":
        attrs = dict(zip(("x1","y1","x2","y2"), map(_number, params)))
        gradient = _element(defs, "linearGradient", id=prefix, gradientUnits="userSpaceOnUse",
                            gradientTransform=transform, **attrs)
    else:
        cx, cy, rx, ry = params
        matrix = (sx*rx,0,0,sy*ry,tx+sx*cx,ty+sy*cy)
        gradient = _element(defs, "radialGradient", id=prefix, cx="0", cy="0", r="1",
                            gradientUnits="userSpaceOnUse", gradientTransform="matrix("+
                            " ".join(map(_number, matrix))+")")
    _stops(gradient, np.linspace(0.,1., len(values)), values)
    _put_geometry(parent, geometry, f"url(#{prefix})")
    return kind
