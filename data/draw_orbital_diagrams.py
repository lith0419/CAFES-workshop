"""Draw the diagrams shown in notebooks 01, 04 and 05 (sketches, not calculated energies).

    python draw_orbital_diagrams.py OUTPUT_FOLDER

The notebooks hold the PNG files as cell attachments, so replace them there after a change.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D, ScaledTranslation

INK, ACTIVE = '#111111', '#dbe8fa'
COVALENT, IONIC = '#2a78d6', '#eb8a34'


def canvas(width, height, xlim, ylim, panels=1):
    fig = Figure(figsize=(width, height), facecolor='white')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, panels, squeeze=False)[0]
    for ax in axes:
        ax.set(xlim=xlim, ylim=ylim)
        ax.axis('off')
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99, wspace=0.04)
    return fig, axes


def points_from(ax, x, y):
    """Coordinates in points, measured from the data position (x, y)."""
    return Affine2D().scale(1 / 72) + ax.figure.dpi_scale_trans + ScaledTranslation(x, y, ax.transData)


def level(ax, x, y, electrons='', width=0.8):
    """One orbital centred at x; electrons is '', 'u', 'd' or 'ud'."""
    ax.plot([x - width / 2, x + width / 2], [y, y], color=INK, lw=2, solid_capstyle='butt')
    shift = 5 if len(electrons) == 2 else 0
    for spin, dx in zip(electrons, (-shift, shift)):  # in points, just above the line
        start, end = (3, 27) if spin == 'u' else (27, 3)
        ax.annotate('', xy=(dx, end), xytext=(dx, start), xycoords=points_from(ax, x, y),
                    textcoords=points_from(ax, x, y),
                    arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.6, shrinkA=0, shrinkB=0, mutation_scale=12))


def link(ax, x1, y1, x2, y2):
    ax.plot([x1, x2], [y1, y2], color=INK, lw=1.2, ls=(0, (4, 3)))


def text(ax, x, y, words, size=14, **options):
    ax.text(x, y, words, fontsize=size, color=INK, **{'ha': 'center', 'va': 'center', **options})


def regime(ax, y, strength, words, gap):
    text(ax, 0, y, strength + ' correlation regime', 15, fontweight='bold')
    text(ax, 0, y - gap, words, 13)


def h2_levels(ax, left, right, bonding, antibonding, split, x=0.0):
    """H atoms at x -/+ 2 and the two molecular orbitals between them."""
    level(ax, x - 2, 0, left)
    level(ax, x + 2, 0, right)
    for y, electrons in ((-split, bonding), (split, antibonding)):
        level(ax, x, y, electrons)
        link(ax, x - 1.6, 0, x - 0.4, y)
        link(ax, x + 1.6, 0, x + 0.4, y)


def h2_bond():
    fig, axes = canvas(10, 3.6, (-3, 3), (-3.05, 2.4), panels=2)
    for ax, title, split, electrons, strength, note in (
        (axes[0], r'$R \approx R_e$', 1.0, 'ud', 'Weak', 'one configuration'),
        (axes[1], r'$R \gg R_e$', 0.13, '', 'Strong', 'two equally important configurations'),
    ):
        text(ax, 0, 2.05, title, 18)
        for x, name in ((-2, 'H'), (0, 'H$_2$'), (2, 'H')):
            text(ax, x, 1.55, name, 15)
        h2_levels(ax, 'u', 'd', electrons, '', split)
        text(ax, 0.5, split + 0.17, r'$\sigma_u$', 14, ha='left')
        text(ax, 0.5, -split - 0.17, r'$\sigma_g$', 14, ha='left')
        regime(ax, -2.2, strength, note, 0.5)
    text(axes[1], 0, -1.1, 'σ$_g$ and σ$_u$ have almost\nthe same energy', 13)
    return fig


def h2_methods():
    fig, axes = canvas(11, 4.1, (-3, 3), (-3.1, 2.7), panels=3)
    fig.text(0.5, 0.95, r'H$_2$ at $R \gg R_e$ (the two levels are drawn apart for clarity)', ha='center',
             va='center', fontsize=14, color=INK)
    for ax, name, picture, energy, spin in (
        (axes[0], 'RHF', 'both electrons share σ$_g$', 'too high', 'right'),
        (axes[1], 'UHF', 'one electron on each atom', 'right', 'wrong'),
        (axes[2], 'Exact', 'both configurations, 50 % each', 'right', 'right'),
    ):
        text(ax, 0, 1.75, name, 18, fontweight='bold')
        text(ax, 0, -1.5, picture, 13)
        text(ax, 0, -2.3, 'energy: ' + energy, 14)
        text(ax, 0, -2.8, 'spin: ' + spin, 14)
    for ax, x, bonding, antibonding in ((axes[0], 0, 'ud', ''), (axes[2], -1.3, 'ud', ''), (axes[2], 1.3, '', 'ud')):
        for y, electrons, name in ((-0.7, bonding, r'$\sigma_g$'), (0.5, antibonding, r'$\sigma_u$')):
            level(ax, x, y, electrons)
            text(ax, x + 0.5, y, name, 13, ha='left')
    text(axes[2], 0.05, -0.1, 'and', 14)
    for x, electron, name in ((-1.3, 'u', 'left H'), (1.3, 'd', 'right H')):
        level(axes[1], x, -0.1, electron)
        text(axes[1], x, -0.45, name, 13)
    return fig


def n2_bond():
    fig, axes = canvas(11, 6.5, (-4.6, 4.6), (-6.2, 5.0), panels=2)
    for ax, title, stretched in ((axes[0], r'$R \approx R_e$', False), (axes[1], r'$R \gg R_e$', True)):
        text(ax, 0, 4.6, title, 18)
        for x, name in ((-3, 'N'), (0, 'N$_2$'), (3, 'N')):
            text(ax, x, 3.95, name, 15)
        for y, shell in ((-3.9, 1), (-1.9, 2)):
            half = 0.12 if stretched else 0.5
            for side in (-1, 1):
                level(ax, 2.7 * side, y, 'ud')
                for dy in (-half, half):
                    link(ax, 2.3 * side, y, 0.4 * side, y + dy)
            for dy, parity in ((-half, 'g'), (half, 'u')):
                level(ax, 0, y + dy, '' if stretched else 'ud')
                if not stretched:
                    text(ax, 0.5, y + dy + (0.28 if parity == 'u' else -0.22), rf'${shell}\sigma_{parity}$', 13, ha='left')
        for x in (-4.1, -3.2, -2.3):
            level(ax, x, 1.6, 'u', 0.7)
            level(ax, -x, 1.6, 'd', 0.7)
        if stretched:
            heights = [1.6 + 0.13 * k for k in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)]
            for y in heights:
                level(ax, 0, y, width=1.0)
            for side in (-1, 1):
                for y in (heights[0], heights[-1]):
                    link(ax, 1.9 * side, 1.6, 0.5 * side, y)
            box = (1.0, 2.75)
            regime(ax, -5.25, 'Strong', '6 electrons, 6 nearly equal orbitals: many configurations', 0.55)
        else:
            for y, xs, electrons, name, dx, dy in (
                (0.0, (-0.45, 0.45), 'ud', r'$1\pi_u$', 0.08, -0.2), (1.0, (0,), 'ud', r'$3\sigma_g$', 0.08, 0.42),
                (2.2, (-0.45, 0.45), '', r'$1\pi_g$', -0.55, -0.25), (3.1, (0,), '', r'$3\sigma_u$', 0.08, 0.2),
            ):
                for x in xs:
                    level(ax, x, y, electrons, 0.7)
                edge = xs[-1] + 0.35
                text(ax, edge + dx, y + dy, name, 13, ha='left')
                for side in (-1, 1):
                    link(ax, 1.95 * side, 1.6, edge * side, y)
            box = (-0.45, 3.5)
            regime(ax, -5.25, 'Weak', 'one configuration', 0.55)
        ax.axhspan(*box, color=ACTIVE, zorder=0, lw=0)
        text(ax, -4.5, box[1] - 0.08, 'CAS(6e, 6o)', 12, ha='left', va='top')
    return fig


def lif_states():
    """The two configurations of LiF, and the same two curves as adiabatic and as diabatic states."""
    fig, axes = canvas(13, 4.3, (0, 10), (-1.4, 9.4), panels=3)
    words = axes[0]
    text(words, 5, 9.0, 'Two configurations', 16, fontweight='bold')
    for y, name, fluorine, lithium, color, note in (
        (5.0, 'ionic: Li$^+$ F$^-$', 'ud', '', IONIC, 'both electrons on F'),
        (0.3, 'covalent: Li· ·F', 'u', 'd', COVALENT, 'one electron each'),
    ):
        words.add_patch(Rectangle((0.3, y - 0.9), 9.4, 4.2, facecolor=color, alpha=0.16, lw=0))
        text(words, 0.8, y + 2.7, name, 14, ha='left', fontweight='bold')
        text(words, 9.2, y + 2.7, note, 12, ha='right')
        level(words, 3, y + 0.6, lithium, 2.0)
        level(words, 7, y - 0.1, fluorine, 2.0)
        text(words, 1.8, y + 0.6, 'Li 2s', 12, ha='right')
        text(words, 8.2, y - 0.1, r'F 2p$_\sigma$', 12, ha='left')

    x = np.linspace(0.9, 9.3, 400)
    ionic, covalent, coupling = 9.0 - 13.0 / (x + 0.9), np.full_like(x, 5.4), 0.6
    gap = np.hypot(ionic - covalent, 2 * coupling)
    share = 0.5 * (1 - (ionic - covalent) / gap)      # ionic share of the lower state
    colors = LinearSegmentedColormap.from_list('character', [COVALENT, IONIC])
    for ax, title, note in ((axes[1], 'Adiabatic states', 'ordered by energy: they swap character'),
                            (axes[2], 'Diabatic states', 'keep their character: they cross')):
        text(ax, 5.1, 9.0, title, 16, fontweight='bold')
        text(ax, 5.1, -0.9, note, 13)
        for end in ((9.6, 0.4), (0.5, 8.3)):
            ax.annotate('', xy=end, xytext=(0.5, 0.4), arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.2))
        text(ax, 9.5, 0.0, 'R', 13, va='top')
        text(ax, 0.2, 7.9, 'E', 13)
    for sign, weight, name in ((-1, share, 'S$_0$'), (1, 1 - share, 'S$_1$')):
        y = (ionic + covalent + sign * gap) / 2
        points = np.stack([x, y], axis=1)
        axes[1].add_collection(LineCollection(np.stack([points[:-1], points[1:]], axis=1), colors=colors(weight[:-1]), lw=4, capstyle='round'))
        text(axes[1], 9.5, y[-1], name, 14, ha='left')
    axes[2].plot(x, ionic, color=IONIC, lw=4)
    axes[2].plot(x, covalent, color=COVALENT, lw=4)
    text(axes[2], 8.0, 7.0, 'ionic', 13)
    text(axes[2], 8.0, 4.75, 'covalent', 13)
    return fig


def site(ax, x, y, spins, edge='#6a6a6a', width=1.5):
    """One lattice site (circle) with its electrons: '', 'u', 'd' or 'ud'."""
    ax.plot(x, y, 'o', ms=42, mfc='white', mec=edge, mew=width, zorder=1)
    shift = 5 if len(spins) == 2 else 0
    for spin, dx in zip(spins, (-shift, shift)):
        start, end = (-12, 12) if spin == 'u' else (12, -12)
        ax.annotate('', xy=(dx, end), xytext=(dx, start), xycoords=points_from(ax, x, y), textcoords=points_from(ax, x, y),
                    arrowprops=dict(arrowstyle='-|>', color=INK, lw=1.8, shrinkA=0, shrinkB=0, mutation_scale=13), zorder=2)


def sites(ax, electrons, y=0.0, marked=(), color=IONIC):
    """A row of lattice sites (circles) with their electrons; returns the x position of each site."""
    xs = [2.0 * k - (len(electrons) - 1) for k in range(len(electrons))]
    ax.plot([xs[0], xs[-1]], [y, y], color='#9a9a9a', lw=2, zorder=0)
    for k, (x, spins) in enumerate(zip(xs, electrons)):
        site(ax, x, y, spins, **(dict(edge=color, width=3.5) if k in marked else {}))
    return xs


def ring(ax, electrons, y=0.0, bond=2.0):
    """The same sites on a closed ring; neighbors are ``bond`` apart, as in a row."""
    count = len(electrons)
    angles = 2 * np.pi * (np.arange(count) + 0.5) / count
    radius = bond / (2 * np.sin(np.pi / count))
    xs, ys = radius * np.cos(angles), y + radius * np.sin(angles)
    ax.fill(xs, ys, fill=False, edgecolor='#9a9a9a', lw=2, zorder=0)
    for x, y_site, spins in zip(xs, ys, electrons):
        site(ax, x, y_site, spins)


def hubbard_terms():
    fig, axes = canvas(13, 3.1, (-4, 4), (-2.0, 1.9), panels=3)
    for ax, title, note, electrons, marked in (
        (axes[0], 't: hopping', 'an electron moves to a neighbor\n(like a chemical bond)', ('u', '', 'd'), ()),
        (axes[1], 'U: on-site repulsion', 'the price for two electrons\non the same site', ('u', 'ud', ''), (1,)),
        (axes[2], 'V: neighbor repulsion', 'the price for electrons\non neighboring sites', ('', 'u', 'd'), ()),
    ):
        text(ax, 0, 1.55, title, 16, fontweight='bold')
        text(ax, 0, -1.5, note, 13)
        xs = sites(ax, electrons, marked=marked)
    axes[0].annotate('', xy=(xs[1] - 0.1, 0.7), xytext=(xs[0] + 0.1, 0.7), arrowprops=dict(
        arrowstyle='-|>', color=COVALENT, lw=2.5, mutation_scale=18, connectionstyle='arc3,rad=-0.45'))
    axes[2].plot(xs[1:], [0, 0], color=IONIC, lw=5, zorder=0.5)
    return fig


def hubbard_regimes():
    fig, axes = canvas(13, 2.9, (-6, 6), (-2.75, 1.7), panels=2)
    for ax, title, electrons, strength, note in (
        (axes[0], 'U / |t| small   (short H–H bond)', ('u', 'ud', '', 'd', 'ud', ''), 'Weak', 'electrons move freely: usually a metal'),
        (axes[1], 'U / |t| large   (long H–H bond)', tuple('ududud'), 'Strong', 'one electron per site: a Mott insulator'),
    ):
        text(ax, 0, 1.35, title, 16)
        sites(ax, electrons)
        regime(ax, -1.5, strength, note, 0.8)
    return fig


def hubbard_orders():
    fig, axes = canvas(13, 4.4, (-6, 6), (-4.4, 3.5), panels=2)
    for ax, title, electrons, note, cost in (
        (axes[0], 'Large U: spin-density wave (SDW)', tuple('ududud'), 'one electron per site, spins alternate', 'cost per site: V'),
        (axes[1], 'Large V: charge-density wave (CDW)', ('ud', '', 'ud', '', 'ud', ''), 'pairs and empty sites alternate', 'cost per site: U / 2'),
    ):
        ax.set_aspect('equal')
        text(ax, 0, 3.1, title, 16, fontweight='bold')
        ring(ax, electrons)
        text(ax, 0, -3.1, note, 13)
        text(ax, 0, -3.95, cost, 14)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    for name, draw in (('h2_bond', h2_bond), ('h2_methods', h2_methods), ('n2_bond', n2_bond),
                       ('lif_states', lif_states), ('hubbard_terms', hubbard_terms),
                       ('hubbard_regimes', hubbard_regimes), ('hubbard_orders', hubbard_orders)):
        draw().savefig(output / (name + '.png'), dpi=150)


if __name__ == '__main__':
    main()
