"""Calculate and draw the water orbitals shown in notebook 03 (6-31G, a few seconds).

    python draw_water_orbitals.py OUTPUT_FOLDER

The notebook holds the PNG files as cell attachments, so replace them there after a change.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from pyscf import gto, mcscf, scf

INK, PLUS, MINUS = '#111111', '#2a78d6', '#eb8a34'
BOX_COLORS = {'bonds': '#dbe8fa', 'other': '#eeeeee'}
WIDE, CLOSE = (-2.75, 2.75, -1.25, 2.45), (-1.75, 1.75, -1.3, 1.75)   # left, right, bottom, top in Å


def camera(turn, tilt):
    """Unit vectors right, up and toward the viewer; the molecule lies in the yz plane."""
    a, b = np.radians(turn), np.radians(tilt)
    toward = np.array([np.cos(b) * np.cos(a), -np.cos(b) * np.sin(a), np.sin(b)])
    right = np.array([np.sin(a), np.cos(a), 0.0])
    return right, np.cross(toward, right), toward


FRONT, SIDE = camera(8, 6), camera(50, 16)   # SIDE also shows what points out of the molecular plane


def water(r1, r2, basis='6-31g'):
    return gto.M(atom=f'O 0 0 0; H 0 {-0.7907 * r1} {0.6122 * r1}; H 0 {0.7907 * r2} {0.6122 * r2}', basis=basis, verbose=0)


class Canvas3D:
    """Orbitals of one molecule on a box of points seen from the camera."""

    def __init__(self, mol, view=FRONT, frame=WIDE, contour=0.09, spacing=0.025, depth=2.4):
        self.mol, self.view, self.frame, self.contour = mol, view, frame, contour
        right, up, toward = view
        self.u = np.arange(frame[0], frame[1], spacing)
        self.v = np.arange(frame[2], frame[3], spacing)
        self.w = np.arange(depth, -depth, -0.07)      # from the viewer into the picture
        grid = (self.u[None, :, None, None] * right + self.v[:, None, None, None] * up + self.w[None, None, :, None] * toward)
        self.shape = grid.shape[:3]
        points = grid.reshape(-1, 3) / 0.529177
        self.ao = np.concatenate([mol.eval_gto('GTOval', part).astype(np.float32) for part in np.array_split(points, 40)])

    def picture(self, orbital):
        """RGBA picture of the surface |orbital| = contour; blue and orange are the two signs."""
        values = (self.ao @ np.asarray(orbital, dtype=np.float32)).reshape(self.shape)
        inside = np.abs(values) > self.contour
        rows, columns = np.nonzero(inside.any(axis=2))
        first = inside[rows, columns].argmax(axis=1)
        slopes = np.gradient(np.abs(values), self.v, self.u, self.w)
        normal = -np.stack([slopes[1][rows, columns, first], slopes[0][rows, columns, first], slopes[2][rows, columns, first]], axis=1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-9
        light = np.clip(normal @ (np.array([-0.4, 0.6, 0.7]) / np.sqrt(1.01)), 0, 1)
        sign = values[rows, columns, first] > 0
        color = np.where(sign[:, None], to_rgb(PLUS), to_rgb(MINUS))
        image = np.zeros(self.shape[:2] + (4,))
        image[rows, columns, :3] = np.clip(color * (0.55 + 0.5 * light[:, None]) + 0.25 * light[:, None] ** 12, 0, 1)
        image[rows, columns, 3] = 0.78
        return image


def draw(ax, scene, orbital=None, lengths=False, plane=False):
    """The molecule (and its plane, as a gray sheet), and one orbital on top of it."""
    mol = scene.mol
    atoms = mol.atom_coords(unit='Angstrom')
    flat = np.stack([atoms @ scene.view[0], atoms @ scene.view[1]], axis=1)
    if plane:
        reach = np.abs(atoms).max(axis=0) + 0.55
        sheet = np.array([[0, y, z] for y, z in ((-reach[1], -0.75), (reach[1], -0.75), (reach[1], reach[2]), (-reach[1], reach[2]))])
        ax.fill(sheet @ scene.view[0], sheet @ scene.view[1], color='#c9c9c9', alpha=0.55, lw=0, zorder=0)
    for hydrogen, atom in zip(flat[1:], atoms[1:]):
        distance = np.linalg.norm(atom)
        ax.plot(*zip(flat[0], hydrogen), color='#8a8a8a', lw=3 if distance < 1.5 else 2,
                ls='-' if distance < 1.5 else (0, (2, 2)), zorder=1)
        if lengths:
            ax.text(0.5 * hydrogen[0] + 0.85 * np.sign(hydrogen[0]), 0.5 * hydrogen[1] - 0.25, f'{distance:.1f} Å', fontsize=11, color=INK, ha='center', va='center')
    for (x, y), name, size, face in zip(flat, 'OHH', (17, 13, 13), ('#d64545', 'white', 'white')):
        ax.plot(x, y, 'o', ms=size, mfc=face, mec='#555555', zorder=2)
        ax.text(x, y - 0.01, name, fontsize=9, ha='center', va='center', color='white' if name == 'O' else INK, zorder=4)
    if orbital is not None:
        ax.imshow(scene.picture(orbital), origin='lower', extent=scene.frame, zorder=3, interpolation='bilinear')
    ax.set(xlim=scene.frame[:2], ylim=scene.frame[2:], aspect='equal')
    ax.axis('off')


def share(mol, orbitals, shell):
    ao = mol.search_ao_label(shell)
    return np.einsum('pi,pi->i', orbitals[ao], (mol.intor('int1e_ovlp') @ orbitals)[ao])


def casscf(r1, r2, extra=()):
    """CASSCF with the four O–H orbitals plus the oxygen orbitals in `extra`."""
    mol = water(r1, r2)
    hf = scf.RHF(mol)
    hf.level_shift, hf.max_cycle = 0.3, 200
    hf.kernel()
    oxygen = {name: 1 + int(share(mol, hf.mo_coeff[:, 1:5], shell).argmax()) for name, shell in (('2s', 'O [23]s'), ('2px', 'O [23]px'))}
    bonds = [i for i in range(1, 5) if i not in oxygen.values()]
    ncas = 4 + len(extra)
    cas = mcscf.CASSCF(hf, ncas, 4 + 2 * len(extra))
    cas.fix_spin_(ss=0)
    cas.max_cycle_macro = 200
    cas.kernel(cas.sort_mo([*(oxygen[name] for name in extra), *bonds, 5, 6], base=0))
    if not (hf.converged and cas.converged):
        raise RuntimeError(f'no converged solution at {r1}, {r2} Å')
    occupations, rotation = np.linalg.eigh(cas.fcisolver.make_rdm1(cas.ci, ncas, cas.nelecas))
    order = np.argsort(-occupations)
    active = cas.mo_coeff[:, cas.ncore:cas.ncore + ncas] @ rotation[:, order]
    return mol, active, occupations[order]


def bond_orbitals(r1, r2):
    """σ and σ* of each O–H bond as {(bond, kind): (orbital, occupation)}."""
    mol, natural, occupations = casscf(r1, r2)
    found = {}
    for kind, pair in (('σ', slice(0, 2)), ('σ*', slice(2, 4))):
        block = natural[:, pair]                 # turn the pair so that each orbital belongs to one H atom
        on_h1, on_h2 = (block[ao].T @ (mol.intor('int1e_ovlp') @ block)[ao] for ao in map(mol.search_ao_label, ('1 H', '2 H')))
        difference = on_h2 - on_h1
        rotation = np.linalg.eigh(difference + difference.T)[1]
        local = block @ rotation
        local_occupations = np.einsum('ip,i,ip->p', rotation, occupations[pair], rotation)
        for bond, index in ((1, 0), (2, 1)):
            orbital = local[:, index]
            hydrogen = mol.search_ao_label(f'{bond} H 1s')[0]
            found[bond, kind] = (orbital * np.sign(orbital[hydrogen]), local_occupations[index])
    return mol, found


def new_figure(width, height):
    fig = Figure(figsize=(width, height), facecolor='white')
    FigureCanvasAgg(fig)
    return fig


def words(fig, x, y, text, size=13, **options):
    fig.text(x, y, text, fontsize=size, **{'color': INK, 'ha': 'center', 'va': 'center', **options})


def water_bonds():
    fig = new_figure(13, 7.4)
    for column, (r1, r2, title, strength, note) in enumerate((
        (1.0, 1.0, 'both bonds short', 'Weak', 'σ filled, σ* empty'),
        (1.0, 2.4, 'one bond long', 'Strong', 'bond 2: σ and σ* share 2 electrons'),
        (2.4, 2.4, 'both bonds long', 'Strong', 'σ and σ* of both bonds share 4 electrons'),
    )):
        mol, orbitals = bond_orbitals(r1, r2)
        scene, left = Canvas3D(mol), 0.03 + column * 0.327
        center = left + 0.155
        words(fig, center, 0.97, title, 17)
        draw(fig.add_axes([left + 0.055, 0.76, 0.2, 0.19]), scene, lengths=True)
        for bond, x in ((1, left), (2, left + 0.155)):
            words(fig, x + 0.0775, 0.725, f'bond {bond}', 13, fontweight='bold')
            apart = 0.05 if (r1, r2)[bond - 1] < 1.5 else 0.0
            for kind, y in (('σ*', 0.455 + apart), ('σ', 0.235 - apart)):
                orbital, occupation = orbitals[bond, kind]
                draw(fig.add_axes([x, y, 0.155, 0.183]), scene, orbital)
                words(fig, x + 0.0775, y - 0.008, f'{kind}   {occupation:.2f}', 13)
        words(fig, center, 0.085, strength + ' correlation regime', 15, fontweight='bold')
        words(fig, center, 0.035, note, 12.5)
    axis = fig.add_axes([0.0, 0.18, 0.03, 0.5])
    axis.annotate('', xy=(0.75, 1), xytext=(0.75, 0), arrowprops={'arrowstyle': '-|>', 'color': INK, 'lw': 1.3})
    axis.text(0.3, 0.5, 'energy', rotation=90, ha='center', va='center', fontsize=12, color=INK)
    axis.axis('off')
    return fig


def lone_pair(mol):
    """The filled Hartree–Fock orbital that is O 2px."""
    hf = scf.RHF(mol).run()
    orbital = hf.mo_coeff[:, 1 + int(share(mol, hf.mo_coeff[:, 1:5], 'O [23]px').argmax())]
    return orbital * np.sign(orbital[mol.search_ao_label('O 2px')[0]])


def box(fig, x, y, width, height, kind):
    fig.add_artist(FancyBboxPatch((x, y), width, height, boxstyle='round,pad=0,rounding_size=0.012', lw=0,
                                  facecolor=BOX_COLORS[kind], transform=fig.transFigure, zorder=-1))


def water_five():
    """Where the five orbitals come from: orbitals of the atoms (above) and of the molecule (below)."""
    fig = new_figure(13, 6.4)
    mol, bonds = bond_orbitals(1.0, 1.0)
    atomic = water(1.0, 1.0, 'minao')
    above, below = (Canvas3D(m, SIDE, CLOSE, contour=0.15) for m in (atomic, mol))
    unit, start, step = np.eye(atomic.nao), 0.125, 0.174
    atoms = [('O 2p$_x$', '0 O 2px'), ('O 2p$_y$', '0 O 2py'), ('O 2p$_z$', '0 O 2pz'), ('H 1s', '1 H 1s'), ('H 1s', '2 H 1s')]
    molecule = [('2p$_x$', lone_pair(mol))] + [
        (f'{kind} of bond {bond}', bonds[bond, kind][0]) for kind in ('σ', 'σ*') for bond in (1, 2)]
    for first, count, y, kind, title in (
        (0, 3, 0.53, 'other', 'O 2p: 3 orbitals, 4 electrons'), (3, 2, 0.53, 'other', 'H 1s: 2 orbitals, 2 electrons'),
        (0, 1, 0.02, 'other', 'lone pair, no bond'), (1, 4, 0.02, 'bonds', 'two O–H bonds: 4 orbitals, 4 electrons'),
    ):
        box(fig, start + first * step + 0.004, y, count * step - 0.008, 0.45, kind)
        words(fig, start + (first + count / 2) * step, y + 0.41, title, 13.5, fontweight='bold')
    for column, ((atom, label), (name, orbital)) in enumerate(zip(atoms, molecule)):
        x = start + column * step
        for scene, y, picture, caption in ((above, 0.53, unit[:, atomic.search_ao_label(label)[0]], atom), (below, 0.02, orbital, name)):
            draw(fig.add_axes([x + 0.006, y + 0.07, step - 0.012, 0.3]), scene, picture, plane=True)
            words(fig, x + step / 2, y + 0.035, caption, 13)
    for y, name in ((0.755, 'atoms'), (0.245, 'molecule')):
        words(fig, 0.06, y, name, 15, fontweight='bold')
        words(fig, 0.06, y - 0.055, '5 orbitals\n6 electrons', 12, va='top')
    return fig


def water_fifth_orbital():
    fig = new_figure(11, 4.0)
    for left, name, extra, label in ((0.02, 'O 2s', '2s', 'O 2s'), (0.51, 'lone pair O 2p$_x$', '2px', 'O 2px')):
        mol, active, occupations = casscf(1.9, 2.4, (extra,))
        orbital = active[:, 0] * np.sign(active[mol.search_ao_label(label)[0], 0])
        draw(fig.add_axes([left + 0.03, 0.14, 0.41, 0.74]), Canvas3D(mol, SIDE, (-2.3, 2.3, -1.15, 2.1)), orbital, plane=True)
        words(fig, left + 0.235, 0.94, 'fifth orbital: ' + name, 16)
        words(fig, left + 0.235, 0.07, f'occupation {occupations[0]:.3f}', 13)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    for name, figure in (('water_bonds', water_bonds), ('water_five', water_five),
                         ('water_fifth_orbital', water_fifth_orbital)):
        figure().savefig(output / (name + '.png'), dpi=130)


if __name__ == '__main__':
    main()
