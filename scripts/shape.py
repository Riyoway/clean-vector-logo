"""Convert a full-canvas binary logo region to SVG geometry in source pixels."""

from xml.etree.ElementTree import Element

import contourpy
import numpy as np
from scipy import ndimage, optimize


def _number(value):
    return f'{float(value):.3f}'.rstrip('0').rstrip('.') or '0'


def _point(point):
    return ' '.join(_number(v) for v in point)


def _element(tag, **dimensions):
    return Element(tag, {key: _number(value) for key, value in dimensions.items()})


def _has_flat_notch(points, center, half, radius):
    """Keep shallow, sustained inward steps flanked by the same straight edge."""
    for along in (0, 1):
        normal = 1 - along
        # Marching squares gives one sample per pixel column along a flat side.
        flat = ((abs(points[:, along] - center[along]) < half[along] - radius - 1) &
                (np.abs(points[:, along] % 1 - 0.5) < 1e-6))
        for side in (-1, 1):
            inward = (center[normal] + side * half[normal] - points[:, normal]) * side
            strip = points[flat & (abs(inward) < 2.0)]
            if len(strip) < 15:
                continue
            ordered = strip[np.argsort(strip[:, along])]
            profile = np.rint(-side * ordered[:, normal]).astype(int)
            levels, counts = np.unique(profile, return_counts=True)
            baseline = levels[counts.argmax()]
            if counts.max() < 0.65 * len(profile):
                continue
            cuts = np.r_[0, np.flatnonzero(np.diff(profile)) + 1, len(profile)]
            lengths, values = np.diff(cuts), profile[cuts[:-1]]
            if np.any((values[1:-1] > baseline) & (values[:-2] == baseline) &
                      (values[2:] == baseline) & (lengths[1:-1] >= 3) &
                      (lengths[:-2] >= 5) & (lengths[2:] >= 5)):
                return True
    return False


def _primitive(contour, tolerance):
    x, y = contour.min(axis=0)
    width, height = contour.max(axis=0) - (x, y)
    # Subtract the origin before the shoelace sum, keeping small rings accurate
    # on large artboards. Four marching-square corners trim 0.5 square pixels.
    local = contour - [x, y]
    area = abs(np.sum(local[:-1, 0]*local[1:, 1] - local[1:, 0]*local[:-1, 1])) / 2
    if abs(width * height - area - 0.5) < 1e-6:
        return _element('rect', x=x, y=y, width=width, height=height)
    if min(height, width) < 4:
        return None
    # A primitive must also follow the worst local deviation. A fitted ellipse
    # with excellent global error can otherwise erase a small intentional notch.
    points = contour[:-1]
    center = np.array([x + width / 2, y + height / 2])
    half = np.array([width / 2, height / 2])
    limit = min(tolerance, 0.7)

    def matches(distance):
        absolute = abs(distance)
        return absolute.mean() < 0.17 + 0.27 * limit and absolute.max() < 0.47 + 0.86 * limit

    def ellipse_distance(parameters):
        cx, cy, rx, ry = parameters
        delta = points - [cx, cy]
        scaled = delta / [rx, ry]
        # First-order Euclidean distance to the ellipse, exact at the axes.
        gradient = 2 * np.linalg.norm(scaled / [rx, ry], axis=1)
        return (np.sum(scaled ** 2, axis=1) - 1) / np.maximum(gradient, 1e-7)

    coverage = area / (width * height)
    if 0.65 < coverage < 0.88:
        initial = np.r_[center, half]
        fit = optimize.least_squares(ellipse_distance, initial,
                                     bounds=(initial - 0.8, initial + 0.8), max_nfev=25)
        cx, cy, rx, ry = fit.x
        radius = (rx + ry) / 2
        if abs(rx - ry) < 0.4 and matches(np.linalg.norm(points - [cx, cy], axis=1) - radius):
            return _element('circle', cx=cx, cy=cy, r=radius)
        if matches(ellipse_distance(fit.x)):
            return _element('ellipse', cx=cx, cy=cy, rx=rx, ry=ry)

    if coverage >= 0.74:
        def box_distance(parameters):
            left, top, right, bottom, fraction = parameters
            size = np.array([(right-left)/2, (bottom-top)/2])
            radius = fraction * min(size)
            delta = abs(points - [(left+right)/2, (top+bottom)/2]) - size + radius
            return np.linalg.norm(np.maximum(delta, 0), axis=1) + np.minimum(delta.max(axis=1), 0) - radius

        # Minimum and maximum mask coordinates are noisy estimates of straight
        # sides. Jointly fit sides and radius, with robust loss for isolated specks.
        bounds = np.array([x, y, x+width, y+height])
        missing_area = max(0, width * height - area)
        fraction = np.clip(np.sqrt(missing_area / (4 - np.pi)) / min(half), 0, 1)
        initial = np.r_[bounds, fraction]
        # Poor initial agreement cannot be fixed by moving the four sides a pixel.
        if np.quantile(abs(box_distance(initial)), 0.90) > 4:
            return None
        shift = min(1.75, min(half) * 0.25)
        low = np.r_[bounds - shift, 0]; high = np.r_[bounds + shift, 1]
        low[:2] = np.maximum(low[:2], 0)
        fit = optimize.least_squares(box_distance, initial, bounds=(low, high),
                                     loss='soft_l1', f_scale=0.45, max_nfev=35)
        left, top, right, bottom, fraction = fit.x
        size = np.array([(right-left)/2, (bottom-top)/2]); radius = fraction * min(size)
        fitted_center = np.array([(right+left)/2, (bottom+top)/2])
        distance = box_distance(fit.x)
        absolute = abs(distance)
        # A few one-pixel measurement outliers should not dictate the entire
        # contour. A hard local bound still rejects genuinely cut-away corners.
        noise = limit * np.clip((min(height, width)-5)/18, 0, 1)
        acceptable = (absolute.mean() < 0.19 + 0.47*noise and
                      np.quantile(absolute, 0.95) < 0.61 + 1.22*noise and
                      absolute.max() < 0.65 + 2.15*noise)
        if ((matches(distance) or acceptable) and
                not _has_flat_notch(points, fitted_center, size, radius)):
            dimensions = dict(x=left, y=top, width=right-left, height=bottom-top)
            if radius >= 0.65:
                dimensions['rx'] = radius
            return _element('rect', **dimensions)
    return None


def _primitive_subpath(element):
    """Express an analytic hole or island within a single even-odd path."""
    p = {key: float(value) for key, value in element.attrib.items()}
    if element.tag in ('circle', 'ellipse'):
        cx, cy = p['cx'], p['cy']
        rx, ry = (p['r'], p['r']) if element.tag == 'circle' else (p['rx'], p['ry'])
        arc = 'A' + _point([rx, ry]) + ' 0 1 0 '
        left, right = _point([cx-rx, cy]), _point([cx+rx, cy])
        return 'M' + left + arc + right + arc + left + 'Z'
    x, y, w, h = (p[key] for key in ('x', 'y', 'width', 'height'))
    r = p.get('rx', 0)
    if not r:
        return 'M' + _point([x, y]) + 'H' + _number(x+w) + 'V' + _number(y+h) + 'H' + _number(x) + 'Z'
    arc = 'A' + _point([r, r]) + ' 0 0 1 '
    return ''.join(('M', _point([x+r, y]), 'H', _number(x+w-r), arc, _point([x+w, y+r]),
                    'V', _number(y+h-r), arc, _point([x+w-r, y+h]), 'H', _number(x+r), arc,
                    _point([x, y+h-r]), 'V', _number(y+r), arc, _point([x+r, y]), 'Z'))


def _resample(polyline):
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1))]
    perimeter = distance[-1]
    count = max(8, int(np.ceil(perimeter / 0.75)))
    positions = np.arange(count) * (perimeter / count)
    points = np.column_stack([np.interp(positions, distance, polyline[:, axis]) for axis in (0, 1)])
    return points, perimeter / count


def _unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def _corners(points, spacing):
    """Find persistent turns, suppressing one-pixel staircase direction changes."""
    count = len(points)
    near = min(max(2, round(2.8 / spacing)), count // 7)
    far = min(max(near + 1, round(5.7 / spacing)), count // 5)
    if near < 2:
        return []

    def turns(step):
        a = points - np.roll(points, step, axis=0)
        b = np.roll(points, -step, axis=0) - points
        return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.sum(a * b, axis=1))

    first, second = turns(near), turns(far)
    score = np.where(first * second > 0, np.minimum(abs(first), abs(second)), 0)
    peaks = np.flatnonzero((score >= np.radians(40)) &
                           (score >= ndimage.maximum_filter1d(score, 2 * near + 1, mode='wrap') - 1e-10))
    chosen = []
    for index in sorted(peaks, key=lambda i: -score[i]):
        if all(min(abs(index - k), count - abs(index - k)) > near for k in chosen):
            chosen.append(int(index))
    return sorted(chosen)


def _line_error(points):
    delta = points[-1] - points[0]
    length_squared = np.dot(delta, delta)
    if length_squared < 1e-12:
        return np.max(np.linalg.norm(points - points[0], axis=1))
    at = np.clip((points - points[0]) @ delta / length_squared, 0, 1)
    return np.max(np.linalg.norm(points - points[0] - at[:, None] * delta, axis=1))


def _fit_section(points, start_tangent, end_tangent, tolerance):
    """Fit one open interval; insert a knot at the largest geometric residual."""
    if len(points) <= 2 or _line_error(points) <= tolerance:
        return ['L' + _point(points[-1])]
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    u = distances / distances[-1]
    start, end = points[0], points[-1]
    for attempt in range(4):
        t = u[:, None]
        s = 1 - t
        b0, b1, b2, b3 = s**3, 3*s*s*t, 3*s*t*t, t**3
        baseline = (b0 + b1) * start + (b2 + b3) * end
        matrix = np.stack([b1 * start_tangent, -b2 * end_tangent], axis=-1).reshape(-1, 2)
        arms = np.linalg.lstsq(matrix, (points - baseline).ravel(), rcond=None)[0]
        if not np.all((arms > 0) & (arms <= distances[-1] * 0.85)):
            arms[:] = np.linalg.norm(end - start) / 3
        control1 = start + arms[0] * start_tangent
        control2 = end - arms[1] * end_tangent
        estimate = b0*start + b1*control1 + b2*control2 + b3*end
        residual = estimate - points
        errors = np.linalg.norm(residual, axis=1)
        if errors.max() <= tolerance:
            return ['C' + ' '.join(map(_point, (control1, control2, end)))]
        if attempt < 3:
            derivative = 3*s*s*(control1-start) + 6*s*t*(control2-control1) + 3*t*t*(end-control2)
            update = np.sum(residual * derivative, axis=1) / np.maximum(np.sum(derivative**2, axis=1), 1e-12)
            proposed = np.clip(u - update, 0, 1)
            # Force monotonic parameters, even when the interval almost closes.
            if np.any(np.diff(proposed) <= 0):
                break
            u = proposed
    lower = max(1, int(len(points) * 0.12))
    split = int(np.clip(np.argmax(errors), lower, len(points) - 1 - lower))
    inside = min(2, split, len(points) - 1 - split)
    tangent = _unit(points[split + inside] - points[split - inside])
    return (_fit_section(points[:split + 1], start_tangent, tangent, tolerance) +
            _fit_section(points[split:], tangent, end_tangent, tolerance))


def _outline(polyline, tolerance):
    lower, upper = polyline.min(axis=0), polyline.max(axis=0)
    points, spacing = _resample(polyline)
    if min(upper - lower) <= 2:
        # A one-pixel stroke or counter needs the measured outline on both sides.
        smooth = points
        tolerance = min(tolerance, 0.16)
    else:
        smooth = ndimage.gaussian_filter1d(points, min(1.25, 0.68 + tolerance) / spacing, axis=0, mode='wrap')
    corners = _corners(points, spacing)
    for i in corners:
        # Reconstruct the intersection of the adjacent edge tangents. This restores
        # polygon tips and orthogonal vertices rounded by the marching-squares cell.
        k = min(5, max(2, len(points) // 10))
        before = points[(i - np.arange(2, k + 2)) % len(points)]
        after = points[(i + np.arange(2, k + 2)) % len(points)]
        left = _unit(before[0] - before[-1]); right = _unit(after[-1] - after[0])
        mat = np.column_stack([left, -right]); corner = points[i]
        if abs(np.linalg.det(mat)) > 0.30:
            a, _ = np.linalg.solve(mat, after.mean(axis=0) - before.mean(axis=0))
            projected = before.mean(axis=0) + a * left
            if np.linalg.norm(projected - corner) <= 1.4:
                corner = np.clip(projected, lower, upper)
        smooth[i] = corner

    # Several spans on a smooth closed curve avoid fitting a loop with coincident ends.
    anchors = list(corners)
    if len(anchors) < 2:
        offset = anchors[0] if anchors else 0
        anchors = sorted((offset + np.arange(4) * len(points) // 4) % len(points))
    result = ['M' + _point(smooth[anchors[0]])]
    for i, start in enumerate(anchors):
        end = anchors[(i + 1) % len(anchors)]
        length = (end - start) % len(points)
        section = smooth[(start + np.arange(length + 1)) % len(points)]
        reach = min(4, max(1, (len(section) - 1) // 3))
        tangent0 = (_unit(section[reach] - section[0]) if start in corners else
                    _unit(smooth[(start + 2) % len(smooth)] - smooth[(start - 2) % len(smooth)]))
        tangent1 = (_unit(section[-1] - section[-1-reach]) if end in corners else
                    _unit(smooth[(end + 2) % len(smooth)] - smooth[(end - 2) % len(smooth)]))
        result.extend(_fit_section(section, tangent0, tangent1, tolerance))
    return ''.join(result) + 'Z'


def region_shape(mask, *, tolerance=0.45):
    """Return rect/circle/ellipse/path geometry for an H×W mask, or None when empty.

    Coordinates use SVG's pixel-edge convention. Holes and disconnected paths share
    one even-odd fill. Tolerance is in source pixels and controls curve fitting.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError('mask must be a two-dimensional array')
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('tolerance must be a finite positive number of source pixels')
    rows = np.flatnonzero(mask.any(axis=1)); columns = np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        return None
    x, y = int(columns[0]), int(rows[0])
    crop = mask[y:rows[-1]+1, x:columns[-1]+1]
    if np.all(crop):
        return _element('rect', x=x, y=y, width=crop.shape[1], height=crop.shape[0])
    # Padding closes components that end on the canvas edge; the half pixel maps
    # contour samples back from pixel centers to SVG coordinates.
    field = np.pad(crop.astype(np.uint8), 1)
    tracer = contourpy.contour_generator(x=x + np.arange(field.shape[1]) - 0.5,
                                         y=y + np.arange(field.shape[0]) - 0.5, z=field)
    contours = tracer.lines(0.5)
    parts = []
    for contour in contours:
        primitive = _primitive(contour, tolerance)
        if primitive is not None and len(contours) == 1:
            return primitive
        parts.append(_primitive_subpath(primitive) if primitive is not None else _outline(contour, tolerance))
    return Element('path', {'d': ''.join(parts), 'fill-rule': 'evenodd'})
