"""
Unfolded layout visualization for poppy Fresnel optical systems.

The beam is drawn from a paraxial thin-lens trace of the marginal ray (clipped by
circular and rectangular apertures) and the chief ray, so it is an approximate,
geometric outline; apertures that define or clip the beam are drawn as stops.
Optional thumbnails (intensity, or the OPD/transmission of the optics) are sampled on
the wavefronts of a monochromatic propagation via OpticalModel.run_mono.

Compound optical systems are flattened into one optical axis. Fraunhofer subsystems
(e.g., a semi-analytic coronagraph) have no distances: they keep the ray heights and the
chief-ray angle but collimate the beam, as poppy restarts the next Fresnel system with a
waist at its first plane, and their image-plane optics are drawn at the next geometric
focus. Subsystems whose beam sizes differ by more than `split_ratio` (e.g., telescope vs.
instrument) are drawn in separate panels, unless the panels are given with `split`.
Planes reached by a negative distance (virtual planes) are greyed.

Requires plotly, plus kaleido for static (PDF/PNG/SVG) export. Neither is a
poppy_utils dependency.

Example
-------
>>> from poppy_utils import layout
>>> fig = layout.plot_layout('oap_relay.toml', tiptilt=[(0, 0), (0, 20)], exaggerate=10,
...                          thumbnails=['IFP', 'XP'], thumbnail_kind=['intensity', 'opd'],
...                          filename='layout.pdf')
"""
from math import copysign

import astropy.units as u
import numpy as np
import poppy
from matplotlib import colormaps
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from .toml_optical_system import OpticalModel, load_optical_system_into_model

try:
    import plotly.graph_objects as go
except ImportError as err:
    raise ImportError('poppy_utils.layout requires plotly (and kaleido for PDF export): '
                      'pip install plotly kaleido') from err

COLORS = ['#c2185b', '#f77f00', '#2a9d8f', '#1d7fd1', '#8e5bd6']  # one per tip/tilt
INK, VIRTUAL, DETECTOR = '#2b2d42', '#a0a3b1', '#3d5a98'
PANEL_PX, THUMB_PX, GAP_PX, THUMB_GAP_PX = 300, 172, 90, 45  # vertical layout, in pixels
CAPTION_PX, ROW_GAP_PX = 18, 6  # thumbnail caption height and spacing between thumbnail rows
KINDS = {'intensity': 'Intensity', 'opd': 'OPD', 'transmission': 'Transmission'}  # thumbnail kinds
LABEL_PX, CHAR_PX = 15, 7  # label row height and approximate character width


def _parts(plane):
    """Components of a (possibly compound) optic."""
    return getattr(plane, 'opticslist', [plane])


def _np(a):
    """numpy array from a numpy or cupy array (or scalar)."""
    return np.asarray(a.get() if hasattr(a, 'get') else a)


def _half_aperture(c, axis):
    """Half-size [m] of a circular or rectangular (unrotated) aperture along `axis`, else None."""
    if isinstance(c, poppy.CircularAperture):
        return c.radius.to_value(u.m)
    if isinstance(c, poppy.RectangleAperture):
        return (c.width if axis == 'x' else c.height).to_value(u.m) / 2


def _flatten(osys):
    """Subsystems and flattened planes [(plane, distance [m] or None for Fraunhofer, subsystem index)]."""
    systems = getattr(osys, 'optsyslist', [osys])
    planes = [(p, None if not hasattr(s, 'distances') else s.distances[i].to_value(u.m), k)
              for k, s in enumerate(systems) for i, p in enumerate(s.planes)]
    return systems, planes


def _trace(planes, r0, theta, axis):
    """
    Paraxial trace of the marginal ray (starting at height r0 [m]) and of a chief ray
    entering at angle theta [rad]. Fraunhofer subsystems collimate the beam (see module notes).

    Returns arrays of the marginal and chief ray heights [m] after each plane, and of the
    half-size [m] of the aperture that defines (within 0.1%) or clips the beam (else nan).
    """
    ym, um, yc, uc = r0, 0.0, 0.0, theta
    out = []
    for plane, d, _ in planes:
        ym, yc, stop = ym + um * (d or 0), yc + uc * (d or 0), np.nan
        um = 0.0 if d is None else um
        for c in _parts(plane) if d is not None else []:
            r = _half_aperture(c, axis)
            if r is not None and abs(ym) > r * (1 - 1e-3):  # a stop: shrink the marginal ray to it
                um, ym, stop = um * min(r / abs(ym), 1), copysign(min(r, abs(ym)), ym), r
            if isinstance(c, poppy.QuadraticLens):
                f = c.fl.to_value(u.m)
                um, uc = um - ym / f, uc - yc / f
        out.append((ym, yc, stop))
    return np.array(out).T


def _next_focus(z, ym, virtual, i):
    """z of the first real (not virtual) marginal-ray zero crossing after plane i (z[i] if there is none)."""
    for k in range(i + 1, len(z)):
        if z[k] > z[k - 1] and not virtual[k - 1] and ym[k - 1] != 0 and ym[k - 1] * ym[k] <= 0:
            return z[k - 1] + (z[k] - z[k - 1]) * ym[k - 1] / (ym[k - 1] - ym[k])
    return z[i]


def _split(split, planes, zp):
    """
    Panels [[plane indices], ...] starting at the given planes (index or name) or at a distance
    along the axis (Quantity), and the distance [m] each panel starts at (None: at a plane).
    """
    names = [[p.name] + [c.name for c in _parts(p)] for p, _, _ in planes]
    starts = {0: None}
    for s in split:
        if isinstance(s, u.Quantity):  # cut the segment that contains z
            z = s.to_value(u.m)
            after = np.nonzero(zp >= z)[0]
            if not len(after) or after[0] == 0:
                raise ValueError(f'split: {s} is outside the optical system')
            starts[after[0]] = z
        elif isinstance(s, str):
            i = next((i for i, n in enumerate(names) if s in n), None)
            if i is None:
                raise ValueError(f'split: no plane named {s!r}')
            starts.setdefault(i, None)
        elif isinstance(s, (int, np.integer)):
            starts.setdefault(int(s) % len(planes), None)
        else:
            raise TypeError(f'split: {s!r} is not a plane index, a plane name or a distance (astropy Quantity)')
    b = sorted(starts) + [len(planes)]
    return [list(range(i, j)) for i, j in zip(b[:-1], b[1:])], [starts[i] for i in b[:-1]]


def _forward(z, *ys):
    """
    Runs [(z, *ys), ...] of a polyline, keeping only where it reaches beyond every earlier z:
    drops virtual retraces and re-propagation over already drawn space.
    """
    runs, cur, zmax = [], [], -np.inf
    for k, zk in enumerate(z):
        if zk < zmax - 1e-9:
            runs, cur = runs + [cur] if cur else runs, []
            continue
        if not cur and k and z[k - 1] < zmax < zk:  # resume where the path passes zmax
            f = (zmax - z[k - 1]) / (zk - z[k - 1])
            cur.append([zmax] + [y[k - 1] + f * (y[k] - y[k - 1]) for y in ys])
        cur.append([zk] + [y[k] for y in ys])
        zmax = max(zmax, zk)
    return [np.array(r).T for r in runs + [cur] if r]


def _interp(a, zp, i, z):
    """Value of per-plane array a at distance z on the segment from plane i - 1 to plane i."""
    f = (z - zp[i - 1]) / (zp[i] - zp[i - 1]) if zp[i] != zp[i - 1] else 1.0
    return a[i - 1] + f * (a[i] - a[i - 1])


def _panels(systems, planes, extent, split_ratio):
    """Split subsystems into panels of similar beam size: [[plane indices], ...]."""
    scale = {k: max([extent[i] for i, (_, d, s) in enumerate(planes) if s == k] + [1e-12])
             for k, s in enumerate(systems) if hasattr(s, 'distances')}
    panels, pending, cur = [], [], None
    for k in range(len(systems)):
        if k not in scale:  # Fraunhofer: drawn downstream, so attach to the next panel
            pending.append(k)
            continue
        if cur is None or max(scale[k] / cur, cur / scale[k]) > split_ratio:
            panels.append([])
            cur = scale[k]
        panels[-1] += pending + [k]
        cur, pending = max(cur, scale[k]), []
    panels[-1] += pending
    return [[i for i, p in enumerate(planes) if p[2] in ks] for ks in panels]


def _glyph(parts, z, h, span, color, aperture, stopped):
    """
    Schematic symbols for an element made of poppy optics `parts` at z, with half-height h [mm].
    aperture: smallest aperture half-size [mm] (or None); stopped: whether it defines/clips the beam.
    """
    out = []
    plain = all(isinstance(p, (poppy.ScalarTransmission, poppy.CircularAperture, poppy.RectangleAperture))
                for p in parts)
    if aperture is not None and (stopped or plain):  # bars outside the aperture; capped if a stop
        r, top, w = aperture, max(h, 1.2 * aperture), 0.008 * span
        x, y = [z, z, None, z, z], [r, top, None, -r, -top]
        if stopped:
            x, y = x + [None, z - w, z + w, None, z - w, z + w], y + [None, r, r, None, -r, -r]
        out.append(go.Scatter(x=x, y=y, mode='lines', line=dict(color=color, width=3 if stopped else 1.5)))
        if plain:
            return out
    lenses = [p for p in parts if isinstance(p, poppy.QuadraticLens)]
    if any(isinstance(p, poppy.Detector) for p in parts):
        w = 0.012 * span
        return out + [go.Scatter(x=[z, z + w, z + w, z, z], y=[-h / 3, -h / 3, h / 3, h / 3, -h / 3],
                                 mode='lines', fill='toself', fillcolor=DETECTOR, line_color=DETECTOR)]
    if lenses:  # arrowheads point outward for converging, inward for diverging
        ends = ['triangle-down', 'triangle-up'][::1 if lenses[0].fl.value > 0 else -1]
        return out + [go.Scatter(x=[z, z], y=[-h, h], mode='lines+markers', line=dict(color=color, width=2),
                                 marker=dict(symbol=ends, size=11, color=color))]
    if any(p.planetype == poppy.optics.PlaneType.image for p in parts):  # focal-plane mask
        return out + [go.Scatter(x=[z, z], y=[-h / 4, h / 4], mode='lines', line=dict(color=color, width=4))]
    if plain:  # plain plane
        return out + [go.Scatter(x=[z, z], y=[-h, h], mode='lines',
                                 line=dict(color=color, width=1.5, dash='dash'))]
    # anything else (flat mirror, WFE, apodizer, DM, polarizer, ...): solid line
    return out + [go.Scatter(x=[z, z], y=[-h, h], mode='lines', line=dict(color=color, width=4))]


def _label(names):
    """Short label for a group of planes: unique name prefixes (OAP1, OAP1_power -> OAP1)."""
    pre = list(dict.fromkeys(n.split('_')[0] for n in names))
    return ' / '.join(pre[:2]) + (' …' if len(pre) > 2 else '')


def _stagger(z, labels, units_per_px):
    """Row index per label (z ascending) so that neighbouring labels don't overlap."""
    ends, rows = [], []
    for zi, s in zip(z, labels):
        half = (CHAR_PX * len(s) + 12) * units_per_px / 2
        r = next((r for r, e in enumerate(ends) if zi - half > e), len(ends))
        ends[r:r + 1] = [zi + half]
        rows.append(r)
    return rows


def _image(v, cmap, mask=None, circles=(), size=320, bg=(0.94, 0.94, 0.95)):
    """
    PIL image (resampled to `size` pixels) of values v in [0, 1] (masked-out pixels in bg), array
    origin at the bottom, with dashed circles [(y, x, radius [pix of v], color), ...].
    """
    rgb = colormaps[cmap](np.clip(v, 0, 1))[..., :3]
    if mask is not None:
        rgb[~mask] = bg
    img = Image.fromarray(np.flipud((255 * rgb).astype(np.uint8)))
    k = size / max(img.size)  # resample to a fixed size: keeps static exports light
    img = img.resize((round(k * img.width), round(k * img.height)), Image.NEAREST if k > 1 else Image.BOX)
    draw = ImageDraw.Draw(img)
    for y, x, r, color in circles:
        y = v.shape[0] - 1 - y  # flipped
        box = [k * (x - r + 0.5), k * (y - r + 0.5), k * (x + r + 0.5), k * (y + r + 0.5)]
        for a in range(0, 360, 15):  # dark-edged dashes, visible on any map
            draw.arc([box[0] - 1, box[1] - 1, box[2] + 1, box[3] + 1], a, a + 9, fill=INK, width=5)
            draw.arc(box, a, a + 9, fill=color, width=3)
    return img


def _centroid(im):
    """Intensity centroid (y, x) [pix] of the beam core (above 1% of the peak, ignoring faint halos)."""
    w = np.where(im > 1e-2 * im.max(), im, 0)
    y, x = np.indices(im.shape)
    return (w * y).sum() / w.sum(), (w * x).sum() / w.sum()


def _jones_phasor(j):
    """
    Scalar phasor for a Jones matrix (2, 2, ny, nx): rms amplitude, and the phase of its
    dominant element in the circular basis (e.g., the vortex phase of a vector vortex mask).
    """
    U = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    jc = np.einsum('ai,abyx,bj->ijyx', U.conj(), j, U).reshape(4, *j.shape[2:])
    dominant = jc[np.argmax((np.abs(jc) ** 2).sum(axis=(1, 2)))]
    return np.sqrt((np.abs(j) ** 2).sum(axis=(0, 1)) / 2) * np.exp(1j * np.angle(dominant))


def _maps(parts, wf, shape):
    """Amplitude transmission and OPD [m] of optics `parts` (without lens power), sampled on wf."""
    t, opd = np.ones(shape), np.zeros(shape)
    for c in parts:
        if isinstance(c, (poppy.QuadraticLens, poppy.Detector)):
            continue
        try:
            ph = _np(c.get_phasor(wf))
            ph = np.broadcast_to(_jones_phasor(ph) if ph.ndim == 4 else ph, shape)
        except Exception:  # not an optic with a phasor on this sampling (e.g., a coordinate transform)
            continue
        try:
            o = np.broadcast_to(_np(c.get_opd(wf)), shape).astype(float)
        except Exception:  # OPD not on the wavefront's sampling (e.g., FITS, Jones): phase of the phasor
            o = np.angle(ph) * wf.wavelength.to_value(u.m) / (2 * np.pi)
        t, opd = t * np.abs(ph), opd + o
    return t, opd


def _intermediate(ws, name, i):
    """The intermediate wavefront at plane `name` (the match nearest index i, else ws[i])."""
    matches = [k for k, w in enumerate(ws) if w.location.split(' ', 1)[-1] == name]
    return ws[min(matches, key=lambda k: abs(k - i))] if matches else ws[i]


def _thumbs(wfs, parts, kinds, radius, floor=1e-4):
    """
    Thumbnails of one plane, in the order of `kinds`: the intensity of each wavefront in wfs (one
    per tilt, normalized to the brightest, log-stretched), and/or the OPD and transmission of
    `parts` over the optic (transmission > 0), with each beam's footprint (traced radius [m],
    centered on its intensity centroid) as a dashed circle and the color scale set by the
    illuminated part. All share one crop, centered on the optical axis (array center) so beam
    offsets show: it frames the footprints and the optic's aperture (if finite) when maps are
    shown, else the beams. Detectors get no maps (None).
    """
    ims = [_np(w.intensity).astype(float) for w in wfs]
    total, peak = sum(ims), max(im.max() for im in ims)
    maps = bool(set(kinds) - {'intensity'}) and not any(isinstance(p, poppy.Detector) for p in parts)
    boxes = [np.nonzero(total > 1e-3 * total.max())]  # [(rows, cols)] to frame
    if maps:
        t, opd = _maps(parts, wfs[0], ims[0].shape)
        try:  # footprints only on planes sampled in length units (not image planes in angle units)
            r = radius / wfs[0].pixelscale.to_value(u.m / u.pixel)
            feet = [(y, x, r, COLORS[j % len(COLORS)]) for j, (y, x) in enumerate(map(_centroid, ims))]
        except u.UnitsError:
            feet = []
        if feet and r > 4:
            boxes = [([y - r, y + r], [x - r, x + r]) for y, x, r, _ in feet]
            edge = np.r_[t[0], t[-1], t[:, 0], t[:, -1]]
            boxes += [np.nonzero(t > 0)] if (t > 0).any() and not (edge > 0).any() else []
    rows, cols = np.concatenate([b[0] for b in boxes]), np.concatenate([b[1] for b in boxes])
    cy, cx = ims[0].shape[0] // 2, ims[0].shape[1] // 2  # optical axis
    half = int(1.2 * max(np.abs(rows - cy).max(), np.abs(cols - cx).max())) + 8
    y0, x0 = max(cy - half, 0), max(cx - half, 0)
    crop = np.s_[y0:cy + half, x0:cx + half]
    out = []
    if maps:
        t, opd = t[crop], opd[crop]
        feet = [(y - y0, x - x0, r, c) for y, x, r, c in feet]
        yy, xx = np.indices(t.shape)
        optic = t > 0 if (t > 0).any() else np.ones_like(t, bool)
        inner = binary_erosion(optic, iterations=2)  # without the (partially transmitting) edge pixels
        lit = inner & np.any([(yy - y) ** 2 + (xx - x) ** 2 <= r ** 2 for y, x, r, _ in feet] or [optic], axis=0)
        lit = lit if lit.any() else (inner if inner.any() else optic)
    for kind in kinds:
        if kind == 'intensity':
            out += [_image(1 + np.log10(np.clip(im[crop] / peak, floor, 1)) / -np.log10(floor), 'inferno')
                    for im in ims]
            continue
        if not maps:  # detector
            out.append(None)
            continue
        if kind == 'transmission':
            v, lo, hi, tol = t, t[lit].min(), t[lit].max(), 1e-6
        else:  # mean removed, symmetric about zero
            v = opd - opd[lit].mean()
            hi = np.abs(v[lit]).max()
            lo, tol = -hi, 1e-13
        flat = v if kind == 'transmission' else np.full(v.shape, 0.5)  # uniform: absolute transmission
        scaled = (v - lo) / (hi - lo) if hi - lo > tol else flat
        out.append(_image(scaled, 'viridis' if kind == 'transmission' else 'RdBu_r', optic, feet))
    return out


def plot_layout(model, tiptilt=(0, 0), axis=None, exaggerate=1, wavelength=None, thumbnails=None,
                thumbnail_kind='intensity', labels=None, rename=None, filename=None, title=None, width=1100,
                split_ratio=10, split=None):
    """
    Plot the unfolded layout of an optical system.

    Parameters
    ----------
    model : OpticalModel or str
        Optical model (a Fresnel or compound optical system), or path to a .toml file.
    tiptilt : tuple or list of tuples
        Input (x, y) tilt(s) in arcsec, as passed to OpticalModel.run_mono. A list
        overlays several beams, e.g. [(0, 0), (0, 30)] for on- and off-axis cases.
    axis : 'x' or 'y', optional
        Transverse axis to draw; selects the tilt component used for the trace.
        Default: the axis with the largest tilt ('y' if there is none).
    exaggerate : float
        Multiply the tilts by this factor in the ray trace only (thumbnails and hover
        text use the actual tilts), to make small field offsets visible.
    wavelength : astropy.Quantity, optional
        Wavelength for the thumbnail propagation. Defaults to the model's.
    thumbnails : True, str or list of str, optional
        Show thumbnails for every element (True) or for those containing the named
        planes, beneath their panel.
    thumbnail_kind : str or list of str
        Thumbnail rows: 'intensity' (one row per tilt, normalized to the brightest
        tilt at each plane), 'opd' (OPD of the element's optics, without lens power)
        and/or 'transmission' (amplitude), sampled on the wavefront at the plane. Maps
        show each tilt's beam footprint (dashed) and are color-scaled to the illuminated
        part of the optic (OPD: mean removed, symmetric about zero).
    labels : list of str, optional
        Label only these elements, given by their default label or the name of any
        plane or sub-optic in them. Default: label every element.
    rename : dict, optional
        Custom label text for elements, keyed like `labels`, e.g.
        {'OAP1_power': 'OAP 1', 'DM / pre-VVC pupil ZWFE …': 'DM'}. Also used for
        thumbnail captions.
    filename : str, optional
        Save to .html, or to any static format kaleido writes (.pdf, .png, .svg).
    title, width
        Figure title and width in pixels.
    split_ratio : float
        Start a new panel when a subsystem's beam size differs by more than this factor.
    split : list, optional
        Start a new panel at each of these instead: a plane, as an index into the
        flattened plane list (shown on hover as #) or a name, or a distance along
        the axis (astropy Quantity), where the beam is cut. Overrides split_ratio.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    if not isinstance(model, OpticalModel):
        model = load_optical_system_into_model(model)
    systems, planes = _flatten(model.osys)
    if not any(hasattr(s, 'distances') for s in systems):
        raise TypeError('plot_layout requires a Fresnel optical system')
    if isinstance(thumbnails, str):
        thumbnails = [thumbnails]
    kinds = [thumbnail_kind] if isinstance(thumbnail_kind, str) else list(thumbnail_kind)
    if set(kinds) - set(KINDS):
        raise ValueError(f'thumbnail_kind must be among {list(KINDS)}')

    # trace the beam(s) along the unfolded axis
    tilts = [tuple(t) for t in np.atleast_2d(tiptilt).tolist()]
    if axis is None:
        tx, ty = np.abs(tilts).max(axis=0)
        axis = 'x' if tx > ty else 'y'
    r0 = model._wf0.w_0.to_value(u.m)
    traces = [_trace(planes, r0, (exaggerate * t['xy'.index(axis)] * u.arcsec).to_value(u.rad), axis)
              for t in tilts]
    rays, stop = [(ym, yc) for ym, yc, _ in traces], 1e3 * traces[0][2]
    zp = np.cumsum([d or 0 for _, d, _ in planes])
    extent = np.max([np.abs(ym) + np.abs(yc) for ym, yc in rays], axis=0)
    virtual = zp < np.maximum.accumulate(zp) - 1e-9
    zdraw = {i: zp[i] if d is not None else _next_focus(zp, rays[0][0], virtual, i)
             for i, (p, d, _) in enumerate(planes)
             if d is not None or p.planetype == poppy.optics.PlaneType.image}  # skip Fraunhofer pupils
    virtual[[i for i, (_, d, _) in enumerate(planes) if d is None]] = False  # placed at a real focus
    if split is not None:
        panels, cuts = _split(split, planes, zp)
    else:
        panels = _panels(systems, planes, extent, split_ratio)
        cuts = [None] * len(panels)

    # elements: planes at the same z in a panel, ascending z
    elements = []
    for idx in panels:
        groups = {}
        for i in idx:
            if i in zdraw:
                groups.setdefault(round(zdraw[i], 9), []).append(i)
        elements.append(sorted(groups.items()))

    # thumbnails: (z, group, plane shown): the named plane, or the group's last real plane of the
    # first subsystem in it
    def pick(g):  # an element can merge a subsystem's planes with a later one's (e.g., after a coronagraph)
        if thumbnails is not True:
            return [i for i in g if planes[i][0].name in thumbnails]
        real = [i for i in g if not virtual[i]] or g
        return [i for i in real if planes[i][2] == planes[real[0]][2]]  # first subsystem to reach it
    sel = [[(z, g, pick(g)[-1]) for z, g in els if thumbnails and pick(g)] for els in elements]
    wfs = [model.run_mono(wavelength=wavelength, tiptilt=t, return_intermediates=True)[1]
           for t in tilts] if any(sel) else []
    tags = [tag for k in kinds for tag in ([(f'{t}″', COLORS[j % len(COLORS)]) for j, t in enumerate(tilts)]
                                           if k == 'intensity' and len(tilts) > 1 else [(KINDS[k], INK)])]

    # vertical layout in pixels, top to bottom; thumbnails no taller than their slot is wide
    thumb_px = [min(THUMB_PX, 0.9 * (width - 100) / max(len(s), 1)) for s in sel]
    rows_px, y = [], 0
    for k in range(len(panels)):
        y += GAP_PX if k else 0
        rows_px.append([y, y + PANEL_PX])
        y += PANEL_PX + (THUMB_GAP_PX + CAPTION_PX + len(tags) * (thumb_px[k] + ROW_GAP_PX) if sel[k] else 0)
    total, top_px = y, 70 + (20 if len(panels) > 1 else 0)
    paper = lambda px: 1 - px / total  # noqa: E731

    fig = go.Figure()
    for k, (idx, els) in enumerate(zip(panels, elements)):
        xa, ya = ('x', 'y') if k == 0 else (f'x{k + 1}', f'y{k + 1}')
        line = list(range(max(idx[0] - 1, 0), idx[-1] + 1))  # include the incoming segment
        cut0, cut1 = cuts[k], cuts[k + 1] if k + 1 < len(panels) else None

        def along(a):  # per-plane values along this panel's beam path, cut at split distances
            v = list(a[line])
            if cut0 is not None:
                v[0] = _interp(a, zp, idx[0], cut0)
            if cut1 is not None:
                v.append(_interp(a, zp, idx[-1] + 1, cut1))
            return np.array(v)

        zline = along(zp)
        beams = [(1e3 * along(yc + ym), 1e3 * along(yc - ym)) for ym, yc in rays]
        zs = np.r_[zline, [z for z, _ in els]]
        x0, x1 = zs.min(), zs.max()
        span = x1 - x0
        x0, x1 = x0 - 0.04 * span, x1 + 0.05 * span
        h = 1.25 * np.abs(beams).max()  # glyph half-height [mm]

        # beams: filled outline between the upper and lower rays
        for j, (t, (up, lo)) in enumerate(zip(tilts, beams)):
            c = COLORS[j % len(COLORS)]
            for n, (zr, ur, lr) in enumerate(_forward(zline, up, lo)):
                fig.add_scatter(x=np.r_[zr, zr[::-1]], y=np.r_[ur, lr[::-1]], fill='toself',
                                fillcolor=c, opacity=0.15, line_width=0, hoverinfo='skip', showlegend=False,
                                xaxis=xa, yaxis=ya)
                for yy in (ur, lr):
                    fig.add_scatter(x=zr, y=yy, mode='lines', line=dict(color=c, width=2), hoverinfo='skip',
                                    name=f'tilt {t}″' + (f' (×{exaggerate:g} in trace)' if exaggerate != 1 else ''),
                                    legendgroup=str(j), xaxis=xa, yaxis=ya,
                                    showlegend=k == 0 and n == 0 and len(tilts) > 1 and yy is ur)

        # optic symbols
        top, texts, renamed, shown, info, zprev = h, [], [], [], [], x0
        for z, g in els:
            parts = [c for i in g for c in _parts(planes[i][0])]
            color = VIRTUAL if virtual[g].all() else INK
            aps = [a for a in (_half_aperture(c, axis) for c in parts) if a is not None]
            stopped = not np.isnan(stop[g]).all()
            for glyph in _glyph(parts, z, h, span, color, 1e3 * min(aps) if aps else None, stopped):
                fig.add_trace(glyph.update(hoverinfo='skip', showlegend=False, xaxis=xa, yaxis=ya))
                top = max([top] + [abs(v) for v in glyph.y if v is not None])
            i = g[-1]
            names = [planes[j][0].name for j in g]
            keys = [_label(names)] + names + [c.name for c in parts]  # what labels/rename may refer to
            texts.append(next((rename[n] for n in keys if n in (rename or {})), keys[0]))
            renamed.append(any(n in (rename or {}) for n in keys))
            shown.append(labels is None or any(n in labels for n in keys))
            lines = [f'<b>{texts[-1]}</b>' + (' (virtual)' if color == VIRTUAL else ''),
                     '<br>'.join(f'#{j} {planes[j][0].name} ({type(planes[j][0]).__name__})' for j in g),
                     f'z = {z:.4f} m (Δz = {z - zprev:.4f} m)', f'beam D ≈ {2e3 * abs(rays[0][0][i]):.3f} mm']
            lines += [f'f = {p.fl.to_value(u.m):.4f} m' for p in parts if isinstance(p, poppy.QuadraticLens)]
            lines += [f'stop: D = {2 * np.nanmin(stop[g]):.3f} mm'] if stopped else []
            if len(tilts) > 1:
                lines += [f'chief ray {t}″: {1e3 * yc[i] / exaggerate:+.3f} mm' for t, (_, yc) in zip(tilts, rays)]
            info.append('<br>'.join(lines))
            zprev = z

        # labels in staggered rows; leave room above them for the propagation arrow
        vis = [n for n, s in enumerate(shown) if s]
        stag = _stagger([els[n][0] for n in vis], [texts[n] for n in vis], (x1 - x0) / (width - 90))
        frac = (LABEL_PX * (max(stag, default=0) + 1) + 30) / PANEL_PX
        ytop = top * (1.06 + 1.15 * frac) / (1 - frac)
        per_px = (ytop + 1.15 * top) / PANEL_PX
        for n, r in zip(vis, stag):
            (z, g), s, txt = els[n], texts[n], info[n]
            fig.add_annotation(x=z, y=1.06 * top + r * LABEL_PX * per_px, text=s, hovertext=txt, showarrow=False,
                               yanchor='bottom', xref=xa, yref=ya, font_size=11,
                               font_color=VIRTUAL if virtual[g].all() else INK)
        if k == 0:
            ya_arr = ytop - 12 * per_px
            fig.add_annotation(x=x1, y=ya_arr, ax=x0, ay=ya_arr, xref=xa, yref=ya, axref=xa, ayref=ya, text='',
                               arrowhead=2, arrowwidth=1.5, arrowcolor=INK)
            fig.add_annotation(x=(x0 + x1) / 2, y=ya_arr, xref=xa, yref=ya, text='Light propagation direction',
                               showarrow=False, yshift=10)
        if len(panels) > 1:
            names = ' + '.join(dict.fromkeys(systems[planes[i][2]].name for i in idx))
            fig.add_annotation(x=0, y=paper(rows_px[k][0]), xref='paper', yref='paper', text=f'<b>{names}</b>',
                               showarrow=False, xanchor='left', yanchor='bottom', yshift=4, font_size=12)

        fig.update_layout({f'xaxis{k + 1 if k else ""}': dict(range=[x0, x1], ticksuffix=' m', showgrid=False,
                                                               domain=[0, 1], anchor=ya),
                           f'yaxis{k + 1 if k else ""}': dict(range=[-1.15 * top, ytop], title=f'{axis} [mm]',
                                                               zeroline=False, anchor=xa,
                                                               domain=[paper(rows_px[k][1]), paper(rows_px[k][0])])})
        fig.add_shape(type='line', x0=x0, x1=x1, y0=0, y1=0, xref=xa, yref=ya, layer='below',
                      line=dict(color='#bbb', width=1, dash='dot'))

        # intensity thumbnails in a row beneath the panel, with leader lines to their element
        if sel[k]:
            b0 = rows_px[k][1] + THUMB_GAP_PX
            slot = (x1 - x0) / len(sel[k])
            nchar = max(int(slot / (x1 - x0) * (width - 100) / CHAR_PX), 3)  # label length that fits a slot
            tpx = thumb_px[k]
            row_top = lambda r: b0 + CAPTION_PX + r * (tpx + ROW_GAP_PX)  # noqa: E731
            for r, (tag, c) in enumerate(tags if len(tags) > 1 else []):  # row tags, left of the rows
                fig.add_annotation(x=0, y=paper(row_top(r) + tpx / 2), xref='paper', yref='paper',
                                   text=tag, textangle=-90, showarrow=False, xanchor='right', xshift=-8,
                                   font=dict(size=11, color=c))
            for j, (z, g, i) in enumerate(sel[k]):
                xc = x0 + (j + 0.5) * slot
                name = planes[i][0].name
                n = els.index((z, g))
                text = texts[n] if thumbnails is True or renamed[n] else name
                text = text if len(text) <= nchar else text[:nchar - 1] + '…'
                ims = [_intermediate(ws, name, i) for ws in wfs]
                parts = [c for j in g if virtual[j] == virtual[i] and planes[j][2] == planes[i][2]
                         for c in _parts(planes[j][0])]
                for r, im in enumerate(_thumbs(ims, parts, kinds, abs(rays[0][0][i]))):
                    if im is None:
                        continue
                    fig.add_layout_image(source=im, xref=xa, yref='paper', x=xc, y=paper(row_top(r)),
                                         sizex=0.9 * slot, sizey=tpx / total, xanchor='center',
                                         yanchor='top', sizing='contain', layer='above')
                fig.add_annotation(x=xc, y=paper(b0), xref=xa, yref='paper', text=text, hovertext=name,
                                   showarrow=False, yanchor='top', font_size=11)
                fig.add_shape(type='line', x0=z, y0=paper(rows_px[k][1] + 25), x1=xc, y1=paper(b0 - 2),
                              xref=xa, yref='paper', line=dict(color='#888', width=1, dash='dot'))

    fig.update_layout(template='simple_white', width=width, height=total + top_px + 30,
                      title=title or model.osys.name, hovermode='closest', margin=dict(l=70, r=30, t=top_px, b=30),
                      font=dict(family='Inter, Helvetica Neue, Arial, sans-serif', color=INK),
                      legend=dict(orientation='h', x=1, xanchor='right', y=1, yanchor='bottom'))

    if filename:
        if str(filename).endswith('.html'):
            fig.write_html(filename)
        else:
            fig.write_image(filename)
    return fig
