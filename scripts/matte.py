"""Conservative exterior cleanup and native SVG transparency."""
import numpy as np
from scipy import ndimage as nd
from xml.etree import ElementTree as ET
from shape import region_shape


def exterior_alpha(rgb, alpha, background, matte_holes=False):
    """Return cleaned opacity, analysis support, optional normalized soft mask, and a note."""
    source = alpha.copy()
    if not source.any():
        raise ValueError("The input is fully transparent.")
    if background in ('auto', 'keep', 'remove'):
        chosen = None
    else:
        if len(background) != 7 or not background.startswith('#'):
            raise ValueError("Use auto, keep, remove, or a hex matte such as #ffffff.")
        chosen = np.array([int(background[s:s+2], 16) for s in (1, 3, 5)])
    note = 'Preserved input alpha'
    if source.min() >= 248 and background != 'keep':
        edge = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1])).astype(float)
        col = np.median(edge, axis=0) if chosen is None else chosen
        distances = np.max(np.abs(rgb.astype(np.int16) - col), axis=-1)
        sides = [distances[0], distances[-1], distances[:, 0], distances[:, -1]]
        steady = all(np.mean(s < 10) > .965 for s in sides)
        flat = distances <= 14
        boundary = np.zeros_like(flat)
        boundary[[0,-1],:] = True
        boundary[:,[0,-1]] = True
        exterior = nd.binary_propagation(boundary & flat, mask=flat)
        # Preserve a full-bleed field and a nearly uniform canvas unless the user selects a matte.
        distinct = (distances > 25).mean()
        eligible = steady and exterior.mean() >= .045 and .0001 < distinct < .94
        force = chosen is not None or background == 'remove'
        if (eligible or force) and exterior.any() and (~exterior).any():
            delete = flat if matte_holes else exterior
            source[delete] = 0
            note = 'Removed uniform matte ' + '#' + ''.join(f'{int(v):02x}' for v in col)
        else:
            note = 'Retained opaque canvas; no unambiguous uniform exterior'
    elif source.min() >= 248:
        note = 'Retained opaque canvas by request'
    elif background not in ('auto','keep'):
        note = 'Preserved existing alpha; explicit matte applies to opaque input only'

    peak = int(source.max())
    if not peak:
        raise ValueError("Matte removed all artwork; retry with --background keep.")
    # Restore near-solid interiors of processed icons, while retaining genuine semitransparency.
    if peak >= 250:
        source[source >= 250] = 255
    peak = int(source.max())
    weak = source > max(1, int(peak * .023))
    components, count = nd.label(weak, structure=np.ones((3,3), bool))
    if count == 0:
        weak = source > 0
        components, count = nd.label(weak, structure=np.ones((3,3), bool))
    ids = np.arange(1, count+1)
    sizes = np.bincount(components.ravel(), minlength=count+1)
    peaks = nd.maximum(source, components, ids)
    keep = (peaks >= max(2, peak*.12)) | (sizes[1:] >= max(24, .00015*weak.size))
    weak = np.r_[False,keep][components]
    source[~weak] = 0
    # Distinguish real shadows/opacity gradients from a one-pixel antialiased contour.
    relative = source.astype(np.float32)/peak
    core = relative >= .49
    feather = weak & (relative < .94) & (relative > .045)
    deep = nd.distance_transform_edt(np.pad(feather,1))[1:-1,1:-1] > 1.85
    soft = deep.sum() > max(8, int(weak.sum()*.0006))
    if soft:
        smooth = nd.gaussian_filter(relative,.58)
        support = weak & (smooth > .023)
        return source, support, smooth, peak/255., note + '; retained soft opacity'
    # Use a local threshold for separately intentional, semitransparent satellites.
    if count and keep.any():
        local_peak = np.r_[0,peaks][components]
        core = weak & (source >= np.maximum(local_peak*.50,1))
        if np.any(keep & (peaks < peak*.94)):
            smooth = nd.gaussian_filter(relative,.45)
            return source, core, smooth, peak/255., note + '; retained translucent marks'
    return source, core, None, peak/255., note


def uniform_island_opacities(support, soft):
    """Use group opacity for uniform translucent marks, preserving just one antialiased edge."""
    if soft is None:
        return None
    labels,count=nd.label(support,structure=np.ones((3,3),bool))
    result={}
    for idx,sl in enumerate(nd.find_objects(labels),1):
        if sl is None:
            continue
        mask=labels[sl]==idx
        inside=nd.binary_erosion(mask,iterations=2)
        if inside.sum()<3:
            return None
        values=soft[sl][inside]
        if np.ptp(values)>.018:
            return None
        result[idx]=float(np.median(values))
    return result


def apply_opacity(defs, group, support, soft, opacity):
    if opacity < .999:
        group.set('opacity', f'{opacity:.6g}')
    if soft is None:
        return
    h,w = support.shape
    mask = ET.SubElement(defs,'mask',id='design-opacity',maskUnits='userSpaceOnUse',
                         maskContentUnits='userSpaceOnUse',x='0',y='0',width=str(w),height=str(h),
                         style='mask-type:luminance', **{'color-interpolation':'sRGB'})
    for level in np.linspace(.025,.985,41):
        inside = (soft >= level) & support
        if not inside.any():
            continue
        geometry = region_shape(inside, tolerance=.50)
        if geometry is None:
            continue
        value = min(255, round((level+.012)*255))
        geometry.set('fill',f'#{value:02x}{value:02x}{value:02x}')
        mask.append(geometry)
    group.set('mask','url(#design-opacity)')
