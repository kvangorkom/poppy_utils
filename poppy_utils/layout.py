"""
Unfolded layout visualization for poppy Fresnel optical systems.

The beam is drawn from a paraxial thin-lens trace of the marginal ray (clipped by
circular apertures) and the chief ray, so it is an approximate, geometric outline.
Optional intensity thumbnails come from a monochromatic propagation via
OpticalModel.run_mono.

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
INK, DETECTOR = '#2b2d42', '#3d5a98'


def _parts(plane):
    """Components of a (possibly compound) optic."""
    return getattr(plane, 'opticslist', [plane])


def _group(osys):
    """Merge planes separated by zero distance into drawn elements: [(z [m], [plane indices]), ...]."""
    z = np.cumsum([d.to_value(u.m) for d in osys.distances])
    groups = []
    for i, d in enumerate(osys.distances):
        if groups and d.value == 0:
            groups[-1][1].append(i)
        else:
            groups.append((z[i], [i]))
    return groups


def _trace(osys, theta):
    """
    Paraxial trace of the marginal ray and of a chief ray entering at angle theta [rad].

    Returns arrays of marginal and chief ray heights [m] after each plane.
    """
    ym, um, yc, uc = osys.pupil_diameter.to_value(u.m) / 2, 0.0, 0.0, theta
    out = []
    for plane, d in zip(osys.planes, osys.distances):
        ym, yc = ym + um * d.to_value(u.m), yc + uc * d.to_value(u.m)
        for c in _parts(plane):
            if isinstance(c, poppy.CircularAperture):
                r = c.radius.to_value(u.m)
                if abs(ym) > r:  # vignetting: shrink the marginal ray
                    um, ym = um * r / abs(ym), copysign(r, ym)
            if isinstance(c, poppy.QuadraticLens):
                f = c.fl.to_value(u.m)
                um, uc = um - ym / f, uc - yc / f
        out.append((ym, yc))
    return np.array(out).T


def _glyph(parts, z, h, span):
    """Schematic symbol for an element made of poppy optics `parts` at z, with half-height h."""
    stops = [p for p in parts if isinstance(p, poppy.CircularAperture)]
    lenses = [p for p in parts if isinstance(p, poppy.QuadraticLens)]
    if any(isinstance(p, poppy.Detector) for p in parts):
        w = 0.012 * span
        return go.Scatter(x=[z, z + w, z + w, z, z], y=[-h / 3, -h / 3, h / 3, h / 3, -h / 3], mode='lines',
                          fill='toself', fillcolor=DETECTOR, line_color=DETECTOR)
    if lenses:  # arrowheads point outward for converging, inward for diverging
        ends = ['triangle-down', 'triangle-up'][::1 if lenses[0].fl.value > 0 else -1]
        return go.Scatter(x=[z, z], y=[-h, h], mode='lines+markers', line=dict(color=INK, width=2),
                          marker=dict(symbol=ends, size=11, color=INK))
    if stops and len(stops) == len(parts):  # bars outside the clear aperture
        r = 1e3 * stops[0].radius.to_value(u.m)
        top = max(h, 1.2 * r)
        return go.Scatter(x=[z, z, None, z, z], y=[r, top, None, -r, -top], mode='lines',
                          line=dict(color=INK, width=4))
    if all(isinstance(p, poppy.ScalarTransmission) for p in parts):  # plain plane
        return go.Scatter(x=[z, z], y=[-h, h], mode='lines', line=dict(color=INK, width=1.5, dash='dash'))
    w = 0.006 * span  # anything else (WFE, apodizer, DM, ...): thin plate
    return go.Scatter(x=[z - w, z + w, z + w, z - w, z - w], y=[-h, -h, h, h, -h], mode='lines',
                      line=dict(color=INK, width=1.5))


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


def plot_layout(model, tiptilt=(0, 0), axis='y', wavelength=None, thumbnails=None, filename=None,
                title=None, width=1100, height=None):
    """
    Plot the unfolded layout of an optical system.

    Parameters
    ----------
    model : OpticalModel or str
        Optical model with a poppy.FresnelOpticalSystem, or path to a .toml file.
    tiptilt : tuple or list of tuples
        Input (x, y) tilt(s) in arcsec, as passed to OpticalModel.run_mono. A list
        overlays several beams, e.g. [(0, 0), (0, 30)] for on- and off-axis cases.
    axis : 'x' or 'y'
        Transverse axis to draw; selects the tilt component used for the trace.
    wavelength : astropy.Quantity, optional
        Wavelength for the thumbnail propagation. Defaults to the model's.
    thumbnails : True, str or list of str, optional
        Show intensity images for every element (True) or for the named ones, beneath
        the layout. Multiple tilts are summed incoherently.
    filename : str, optional
        Save to .html, or to any static format kaleido writes (.pdf, .png, .svg).
    title, width, height
        Figure title and size in pixels.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    if not isinstance(model, OpticalModel):
        model = load_optical_system_into_model(model)
    osys = model.osys
    if not isinstance(osys, poppy.FresnelOpticalSystem):
        raise TypeError('plot_layout requires a poppy.FresnelOpticalSystem')
    if isinstance(thumbnails, str):
        thumbnails = [thumbnails]

    tilts = [tuple(t) for t in np.atleast_2d(tiptilt).tolist()]
    rays = [_trace(osys, (t['xy'.index(axis)] * u.arcsec).to_value(u.rad)) for t in tilts]
    groups = _group(osys)
    names = [osys.planes[idx[0]].name for _, idx in groups]
    zp = np.cumsum([d.to_value(u.m) for d in osys.distances])
    span = zp[-1] - zp[0]
    h = 1.25e3 * max((np.abs(ym) + np.abs(yc)).max() for ym, yc in rays)  # glyph half-height [mm]

    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color='#bbb', width=1, dash='dot'))

    # beams: filled outline between the upper and lower rays
    for k, (t, (ym, yc)) in enumerate(zip(tilts, rays)):
        c, up, lo = COLORS[k % len(COLORS)], 1e3 * (yc + ym), 1e3 * (yc - ym)
        fig.add_scatter(x=np.r_[zp, zp[::-1]], y=np.r_[up, lo[::-1]], fill='toself', fillcolor=c,
                        opacity=0.15, line_width=0, hoverinfo='skip', showlegend=False)
        for y in (up, lo):
            fig.add_scatter(x=zp, y=y, mode='lines', line=dict(color=c, width=2), hoverinfo='skip',
                            name=f'tilt {t}″', legendgroup=str(k), showlegend=len(tilts) > 1 and y is up)

    # optic symbols, and hover info on the labels
    top, info, zprev = h, [], zp[0]
    for (z, idx), name in zip(groups, names):
        parts = [c for i in idx for c in _parts(osys.planes[i])]
        g = _glyph(parts, z, h, span).update(hoverinfo='skip', showlegend=False)
        fig.add_trace(g)
        top = max([top] + [abs(v) for v in g.y if v is not None])
        i = idx[-1]
        lines = [f'<b>{name}</b>', ', '.join(f'{osys.planes[j].name} ({type(osys.planes[j]).__name__})'
                                             for j in idx),
                 f'z = {z:.4f} m (Δz = {z - zprev:.4f} m)', f'beam D ≈ {2e3 * abs(rays[0][0][i]):.3f} mm']
        lines += [f'f = {p.fl.to_value(u.m):.4f} m' for p in parts if isinstance(p, poppy.QuadraticLens)]
        if len(tilts) > 1:
            lines += [f'chief ray {t}″: {1e3 * yc[i]:+.3f} mm' for t, (_, yc) in zip(tilts, rays)]
        info.append('<br>'.join(lines))
        zprev = z
    fig.add_scatter(x=[z for z, _ in groups], y=[1.08 * top] * len(groups), mode='markers+text', text=names,
                    textposition='top center', marker=dict(size=20, opacity=0), hovertext=info,
                    hoverinfo='text', showlegend=False)

    # propagation arrow across the top
    x0, x1 = zp[0] - 0.05 * span, zp[-1] + 0.05 * span
    ya = 1.38 * top
    fig.add_annotation(x=x1, y=ya, ax=x0, ay=ya, xref='x', yref='y', axref='x', ayref='y', text='',
                       arrowhead=2, arrowwidth=1.5, arrowcolor=INK)
    fig.add_annotation(x=(x0 + x1) / 2, y=ya, text='Light propagation direction', showarrow=False, yshift=12)

    # intensity thumbnails in a row beneath the layout, with leader lines to their element
    sel = [k for k, (_, idx) in enumerate(groups)
           if thumbnails is True or (thumbnails and any(osys.planes[i].name in thumbnails for i in idx))]
    if sel:
        wfs = [model.run_mono(wavelength=wavelength, tiptilt=t, return_intermediates=True)[1] for t in tilts]
        slot = (x1 - x0) / len(sel)
        for j, k in enumerate(sel):
            z, idx = groups[k]
            xc = x0 + (j + 0.5) * slot
            fig.add_layout_image(source=_thumb(sum(w[idx[-1]].intensity for w in wfs)), xref='x', yref='paper',
                                 x=xc, y=0.3, sizex=0.9 * slot, sizey=0.28, xanchor='center', yanchor='top',
                                 sizing='contain', layer='above')
            fig.add_annotation(x=xc, y=0.34, xref='x', yref='paper', text=names[k], showarrow=False,
                               yanchor='top', font_size=11)
            fig.add_shape(type='line', x0=z, y0=0.4, x1=xc, y1=0.345, xref='x', yref='paper',
                          line=dict(color='#888', width=1, dash='dot'))

    fig.update_layout(template='simple_white', width=width, height=height or (720 if sel else 420),
                      title=title or osys.name, hovermode='closest', margin=dict(l=60, r=30, t=60, b=30),
                      font=dict(family='Inter, Helvetica Neue, Arial, sans-serif', color=INK),
                      legend=dict(orientation='h', x=1, xanchor='right', y=1, yanchor='bottom'))
    fig.update_xaxes(range=[x0, x1], ticksuffix=' m', showgrid=False)
    fig.update_yaxes(range=[-1.15 * top, 1.55 * top], title=f'{axis} [mm]', zeroline=False,
                     domain=[0.46, 1] if sel else [0, 1])

    if filename:
        if str(filename).endswith('.html'):
            fig.write_html(filename)
        else:
            fig.write_image(filename)
    return fig
