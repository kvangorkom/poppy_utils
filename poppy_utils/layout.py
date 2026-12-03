"""
Unfolded layout visualization for poppy Fresnel optical systems.

The beam is drawn from a paraxial thin-lens trace of the marginal ray (clipped by
circular apertures) and the chief ray, so it is an approximate, geometric outline.
Optional intensity thumbnails come from a monochromatic propagation via
OpticalModel.run_mono.

Compound optical systems are flattened into one optical axis. Fraunhofer subsystems
(e.g., a semi-analytic coronagraph) have no distances: they leave the rays unchanged
and their image-plane optics are drawn at the next geometric focus. Subsystems whose
beam sizes differ by more than `split_ratio` (e.g., telescope vs. instrument) are drawn
in separate panels. Planes reached by a negative distance (virtual planes) are greyed.

Requires plotly, plus kaleido for static (PDF/PNG/SVG) export. Neither is a
poppy_utils dependency.

Example
-------
>>> from poppy_utils import layout
>>> fig = layout.plot_layout('oap_relay.toml', tiptilt=[(0, 0), (0, 20)],
...                          thumbnails=['IFP', 'XP'], filename='layout.pdf')
"""
from math import copysign

import astropy.units as u
import numpy as np
import poppy
from matplotlib import colormaps
from PIL import Image

from .toml_optical_system import OpticalModel, load_optical_system_into_model

try:
    import plotly.graph_objects as go
except ImportError as err:
    raise ImportError('poppy_utils.layout requires plotly (and kaleido for PDF export): '
                      'pip install plotly kaleido') from err

COLORS = ['#e63946', '#1d7fd1', '#2a9d8f', '#f4a261', '#8e5bd6']  # one per tip/tilt
INK, VIRTUAL, DETECTOR = '#2b2d42', '#a0a3b1', '#3d5a98'
PANEL_PX, THUMB_PX, GAP_PX, THUMB_GAP_PX = 300, 190, 90, 45  # vertical layout, in pixels
LABEL_PX, CHAR_PX = 15, 7  # label row height and approximate character width


def _parts(plane):
    """Components of a (possibly compound) optic."""
    return getattr(plane, 'opticslist', [plane])


def _flatten(osys):
    """Subsystems and flattened planes [(plane, distance [m] or None for Fraunhofer, subsystem index)]."""
    systems = getattr(osys, 'optsyslist', [osys])
    planes = [(p, None if not hasattr(s, 'distances') else s.distances[i].to_value(u.m), k)
              for k, s in enumerate(systems) for i, p in enumerate(s.planes)]
    return systems, planes


def _trace(planes, r0, theta):
    """
    Paraxial trace of the marginal ray (starting at height r0 [m]) and of a chief ray
    entering at angle theta [rad]. Fraunhofer subsystems leave the rays unchanged.

    Returns arrays of marginal and chief ray heights [m] after each plane.
    """
    ym, um, yc, uc = r0, 0.0, 0.0, theta
    out = []
    for plane, d, _ in planes:
        ym, yc = ym + um * (d or 0), yc + uc * (d or 0)
        for c in _parts(plane) if d is not None else []:
            if isinstance(c, poppy.CircularAperture):
                r = c.radius.to_value(u.m)
                if abs(ym) > r:  # vignetting: shrink the marginal ray
                    um, ym = um * r / abs(ym), copysign(r, ym)
            if isinstance(c, poppy.QuadraticLens):
                f = c.fl.to_value(u.m)
                um, uc = um - ym / f, uc - yc / f
        out.append((ym, yc))
    return np.array(out).T


def _next_focus(z, ym, virtual, i):
    """z of the first real (not virtual) marginal-ray zero crossing after plane i (z[i] if there is none)."""
    for k in range(i + 1, len(z)):
        if z[k] > z[k - 1] and not virtual[k - 1] and ym[k - 1] != 0 and ym[k - 1] * ym[k] <= 0:
            return z[k - 1] + (z[k] - z[k - 1]) * ym[k - 1] / (ym[k - 1] - ym[k])
    return z[i]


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


def _glyph(parts, z, h, span, color):
    """Schematic symbol for an element made of poppy optics `parts` at z, with half-height h."""
    stops = [p for p in parts if isinstance(p, poppy.CircularAperture)]
    lenses = [p for p in parts if isinstance(p, poppy.QuadraticLens)]
    if any(isinstance(p, poppy.Detector) for p in parts):
        w = 0.012 * span
        return go.Scatter(x=[z, z + w, z + w, z, z], y=[-h / 3, -h / 3, h / 3, h / 3, -h / 3], mode='lines',
                          fill='toself', fillcolor=DETECTOR, line_color=DETECTOR)
    if lenses:  # arrowheads point outward for converging, inward for diverging
        ends = ['triangle-down', 'triangle-up'][::1 if lenses[0].fl.value > 0 else -1]
        return go.Scatter(x=[z, z], y=[-h, h], mode='lines+markers', line=dict(color=color, width=2),
                          marker=dict(symbol=ends, size=11, color=color))
    if stops and len(stops) == len(parts):  # bars outside the clear aperture
        r = 1e3 * stops[0].radius.to_value(u.m)
        top = max(h, 1.2 * r)
        return go.Scatter(x=[z, z, None, z, z], y=[r, top, None, -r, -top], mode='lines',
                          line=dict(color=color, width=4))
    if any(p.planetype == poppy.optics.PlaneType.image for p in parts):  # focal-plane mask
        return go.Scatter(x=[z, z], y=[-h / 4, h / 4], mode='lines', line=dict(color=color, width=4))
    if all(isinstance(p, poppy.ScalarTransmission) for p in parts):  # plain plane
        return go.Scatter(x=[z, z], y=[-h, h], mode='lines', line=dict(color=color, width=1.5, dash='dash'))
    w = 0.006 * span  # anything else (WFE, apodizer, DM, polarizer, ...): thin plate
    return go.Scatter(x=[z - w, z + w, z + w, z - w, z - w], y=[-h, -h, h, h, -h], mode='lines',
                      line=dict(color=color, width=1.5))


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


def _thumb(intensity, floor=1e-4, cmap='inferno'):
    """Log-stretched RGB image of an intensity array, cropped to the beam."""
    im = np.asarray(intensity.get() if hasattr(intensity, 'get') else intensity, dtype=float)
    im = im / im.max()
    rows, cols = np.nonzero(im > 1e-3)
    half = int(0.6 * max(np.ptp(rows), np.ptp(cols))) + 8
    cy, cx = (rows.min() + rows.max()) // 2, (cols.min() + cols.max()) // 2
    im = im[max(cy - half, 0):cy + half, max(cx - half, 0):cx + half]
    rgb = colormaps[cmap]((np.log10(np.clip(im, floor, 1)) - np.log10(floor)) / -np.log10(floor))
    return Image.fromarray(np.flipud((255 * rgb[..., :3]).astype(np.uint8)))  # origin lower


def plot_layout(model, tiptilt=(0, 0), axis='y', wavelength=None, thumbnails=None, labels=None, rename=None,
                filename=None, title=None, width=1100, split_ratio=10):
    """
    Plot the unfolded layout of an optical system.

    Parameters
    ----------
    model : OpticalModel or str
        Optical model (a Fresnel or compound optical system), or path to a .toml file.
    tiptilt : tuple or list of tuples
        Input (x, y) tilt(s) in arcsec, as passed to OpticalModel.run_mono. A list
        overlays several beams, e.g. [(0, 0), (0, 30)] for on- and off-axis cases.
    axis : 'x' or 'y'
        Transverse axis to draw; selects the tilt component used for the trace.
    wavelength : astropy.Quantity, optional
        Wavelength for the thumbnail propagation. Defaults to the model's.
    thumbnails : True, str or list of str, optional
        Show intensity images for every element (True) or for those containing the
        named planes, beneath their panel. Multiple tilts are summed incoherently.
    labels : list of str, optional
        Label only the elements containing these planes. Default: label every element.
    rename : dict, optional
        Custom label text for the elements containing these planes, e.g.
        {'OAP1_power': 'OAP 1', 'VVC': 'Vortex'}. Also used for thumbnail captions.
    filename : str, optional
        Save to .html, or to any static format kaleido writes (.pdf, .png, .svg).
    title, width
        Figure title and width in pixels.
    split_ratio : float
        Start a new panel when a subsystem's beam size differs by more than this factor.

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

    # trace the beam(s) along the unfolded axis
    tilts = [tuple(t) for t in np.atleast_2d(tiptilt).tolist()]
    r0 = model._wf0.w_0.to_value(u.m)
    rays = [_trace(planes, r0, (t['xy'.index(axis)] * u.arcsec).to_value(u.rad)) for t in tilts]
    zp = np.cumsum([d or 0 for _, d, _ in planes])
    extent = np.max([np.abs(ym) + np.abs(yc) for ym, yc in rays], axis=0)
    virtual = zp < np.maximum.accumulate(zp) - 1e-9
    zdraw = {i: zp[i] if d is not None else _next_focus(zp, rays[0][0], virtual, i)
             for i, (p, d, _) in enumerate(planes)
             if d is not None or p.planetype == poppy.optics.PlaneType.image}  # skip Fraunhofer pupils
    virtual[[i for i, (_, d, _) in enumerate(planes) if d is None]] = False  # placed at a real focus
    panels = _panels(systems, planes, extent, split_ratio)

    # elements: planes at the same z in a panel, ascending z
    elements = []
    for idx in panels:
        groups = {}
        for i in idx:
            if i in zdraw:
                groups.setdefault(round(zdraw[i], 9), []).append(i)
        elements.append(sorted(groups.items()))

    # thumbnails: (z, group, plane shown): the named plane, or the last real plane in the group
    pick = lambda g: [i for i in g if planes[i][0].name in thumbnails] if thumbnails is not True else (  # noqa: E731
        [i for i in g if not virtual[i]] or g)
    sel = [[(z, g, pick(g)[-1]) for z, g in els if thumbnails and pick(g)] for els in elements]
    wfs = [model.run_mono(wavelength=wavelength, tiptilt=t, return_intermediates=True)[1]
           for t in tilts] if any(sel) else []

    # vertical layout in pixels, top to bottom
    rows_px, y = [], 0
    for k in range(len(panels)):
        y += GAP_PX if k else 0
        rows_px.append([y, y + PANEL_PX])
        y += PANEL_PX + (THUMB_GAP_PX + THUMB_PX if sel[k] else 0)
    total, top_px = y, 70 + (20 if len(panels) > 1 else 0)
    paper = lambda px: 1 - px / total  # noqa: E731

    fig = go.Figure()
    for k, (idx, els) in enumerate(zip(panels, elements)):
        xa, ya = ('x', 'y') if k == 0 else (f'x{k + 1}', f'y{k + 1}')
        line = list(range(max(idx[0] - 1, 0), idx[-1] + 1))  # include the incoming segment
        zs = np.r_[zp[line], [z for z, _ in els]]
        x0, x1 = zs.min(), zs.max()
        span = x1 - x0
        x0, x1 = x0 - 0.04 * span, x1 + 0.05 * span
        h = 1.25e3 * extent[line].max()  # glyph half-height [mm]

        # beams: filled outline between the upper and lower rays
        for j, (t, (ym, yc)) in enumerate(zip(tilts, rays)):
            c, up, lo = COLORS[j % len(COLORS)], 1e3 * (yc + ym)[line], 1e3 * (yc - ym)[line]
            fig.add_scatter(x=np.r_[zp[line], zp[line][::-1]], y=np.r_[up, lo[::-1]], fill='toself',
                            fillcolor=c, opacity=0.15, line_width=0, hoverinfo='skip', showlegend=False,
                            xaxis=xa, yaxis=ya)
            for yy in (up, lo):
                fig.add_scatter(x=zp[line], y=yy, mode='lines', line=dict(color=c, width=2), hoverinfo='skip',
                                name=f'tilt {t}″', legendgroup=str(j), xaxis=xa, yaxis=ya,
                                showlegend=k == 0 and len(tilts) > 1 and yy is up)

        # optic symbols
        top, texts, shown, info, zprev = h, [], [], [], x0
        for z, g in els:
            parts = [c for i in g for c in _parts(planes[i][0])]
            color = VIRTUAL if virtual[g].all() else INK
            glyph = _glyph(parts, z, h, span, color).update(hoverinfo='skip', showlegend=False, xaxis=xa, yaxis=ya)
            fig.add_trace(glyph)
            top = max([top] + [abs(v) for v in glyph.y if v is not None])
            i = g[-1]
            names = [planes[j][0].name for j in g]
            texts.append(next((rename[n] for n in names if n in (rename or {})), _label(names)))
            shown.append(labels is None or any(n in labels for n in names))
            lines = [f'<b>{texts[-1]}</b>' + (' (virtual)' if color == VIRTUAL else ''),
                     '<br>'.join(f'{planes[j][0].name} ({type(planes[j][0]).__name__})' for j in g),
                     f'z = {z:.4f} m (Δz = {z - zprev:.4f} m)', f'beam D ≈ {2e3 * abs(rays[0][0][i]):.3f} mm']
            lines += [f'f = {p.fl.to_value(u.m):.4f} m' for p in parts if isinstance(p, poppy.QuadraticLens)]
            if len(tilts) > 1:
                lines += [f'chief ray {t}″: {1e3 * yc[i]:+.3f} mm' for t, (_, yc) in zip(tilts, rays)]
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
            for j, (z, g, i) in enumerate(sel[k]):
                xc = x0 + (j + 0.5) * slot
                name = planes[i][0].name
                text = (rename or {}).get(name, texts[els.index((z, g))] if thumbnails is True else name)
                text = text if len(text) <= nchar else text[:nchar - 1] + '…'
                ims = [next((w for w in ws if w.location.split(' ', 1)[-1] == name), ws[i]) for ws in wfs]
                fig.add_layout_image(source=_thumb(sum(w.intensity for w in ims)), xref=xa, yref='paper', x=xc,
                                     y=paper(b0 + 18), sizex=0.9 * slot, sizey=(THUMB_PX - 18) / total,
                                     xanchor='center', yanchor='top', sizing='contain', layer='above')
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
