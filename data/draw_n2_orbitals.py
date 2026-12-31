"""Calculate and draw the N2 active orbitals shown in notebooks 01 and 02 (cc-pVDZ, less than a minute).

    python draw_n2_orbitals.py OUTPUT_FOLDER

The notebooks hold the PNG files as cell attachments, so replace them there after a change.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from pyscf import gto, mcscf, scf

from draw_water_orbitals import INK, Canvas3D, box, new_figure, share, words

BASIS, CORE = 'cc-pvdz', 4   # four filled orbitals (N 1s and 2s) below the six active ones
KINDS = ('σ', 'π', 'π')


def nitrogen(r):
    return gto.M(atom=f'N 0 0 0; N 0 0 {r}', basis=BASIS, verbose=0)


def scene(mol):
    """The molecule lies from left to right; seen a little from above, so that both π directions show."""
    tilt = np.radians(28)
    right, up, toward = np.array([0, 0, 1.0]), np.array([-np.sin(tilt), np.cos(tilt), 0]), np.array([np.cos(tilt), np.sin(tilt), 0])
    middle = mol.atom_coords(unit='Angstrom')[1, 2] / 2
    return Canvas3D(mol, (right, up, toward), (middle - 2.4, middle + 2.4, -1.45, 1.45), contour=0.07)


def draw(ax, view, orbital=None):
    left, right = 0.0, view.mol.atom_coords(unit='Angstrom')[1, 2]
    ax.plot([left, right], [0, 0], color='#8a8a8a', lw=3 if right < 1.5 else 2, ls='-' if right < 1.5 else (0, (2, 2)), zorder=1)
    for x in (left, right):
        ax.plot(x, 0, 'o', ms=14, mfc='#4a62c4', mec='#555555', zorder=2)
        ax.text(x, -0.01, 'N', fontsize=9, ha='center', va='center', color='white', zorder=4)
    if orbital is not None:
        ax.imshow(view.picture(orbital), origin='lower', extent=view.frame, zorder=3, interpolation='bilinear')
    ax.set(xlim=view.frame[:2], ylim=view.frame[2:], aspect='equal')
    ax.axis('off')


def by_direction(mol, orbitals):
    """Order σ, π up, π toward the viewer. A π pair may be turned freely, so point it along y and x."""
    along = [share(mol, orbitals, f'N 2p{axis}') for axis in 'xy']
    pi = np.argsort(-(along[0] + along[1]))[:2]
    sigma = next(i for i in range(3) if i not in pi)
    overlap = mol.intor('int1e_ovlp')
    turned = []
    for axis in 'yx':
        ao = mol.search_ao_label(f'0 N 2p{axis}')[0]
        weights = overlap[ao] @ orbitals[:, pi]
        turned.append(orbitals[:, pi] @ (weights / np.linalg.norm(weights)))
    first = orbitals[:, sigma]
    return [first * np.sign(first[mol.search_ao_label('0 N 2pz')[0]]), *turned]


def natural_orbitals(r):
    """CASSCF(6e, 6o) natural orbitals and occupations: three bonding, then three antibonding."""
    mol = nitrogen(r)
    cas = mcscf.CASSCF(scf.RHF(mol).run(), 6, 6)
    cas.fix_spin_(ss=0)
    cas.kernel()
    if not cas.converged:
        raise RuntimeError(f'CASSCF did not converge at {r} Å')
    occupations, rotation = np.linalg.eigh(cas.fcisolver.make_rdm1(cas.ci, 6, cas.nelecas))
    active = cas.mo_coeff[:, cas.ncore:cas.ncore + 6] @ rotation
    found = {}
    for kind, block in (('*', slice(0, 3)), ('', slice(3, 6))):
        orbitals, numbers = active[:, block], occupations[block]
        pi = np.argsort(-(share(mol, orbitals, 'N 2px') + share(mol, orbitals, 'N 2py')))[:2]
        sigma = next(i for i in range(3) if i not in pi)
        found[kind] = list(zip(by_direction(mol, orbitals), (numbers[sigma], *numbers[pi])))
    return mol, found


def n2_active():
    fig = new_figure(13, 6.0)
    for left, r, strength, note in ((0.04, 1.1, 'Weak', 'bonding orbitals filled, antibonding orbitals empty'),
                                    (0.53, 2.2, 'Strong', 'in each bond, two orbitals share 2 electrons')):
        mol, orbitals = natural_orbitals(r)
        view = scene(mol)
        words(fig, left + 0.23, 0.955, f'R = {r} Å', 17)
        box(fig, left, 0.17, 0.46, 0.735, 'bonds')
        for column, kind in enumerate(KINDS):
            x = left + 0.005 + column * 0.15
            words(fig, x + 0.075, 0.87, f'{kind} bond', 13, fontweight='bold')
            apart = 0.03 if r < 1.5 else 0.0
            for star, y in (('*', 0.55 + apart), ('', 0.265 - apart)):
                orbital, occupation = orbitals[star][column]
                draw(fig.add_axes([x, y, 0.15, 0.25]), view, orbital)
                words(fig, x + 0.075, y - 0.015, f'{kind}{star}   {occupation:.2f}', 13)
        words(fig, left + 0.23, 0.115, strength + ' correlation regime', 15, fontweight='bold')
        words(fig, left + 0.23, 0.055, note, 12.5)
    axis = fig.add_axes([0.0, 0.22, 0.035, 0.6])
    axis.annotate('', xy=(0.75, 1), xytext=(0.75, 0), arrowprops={'arrowstyle': '-|>', 'color': INK, 'lw': 1.3})
    axis.text(0.3, 0.5, 'energy', rotation=90, ha='center', va='center', fontsize=12, color=INK)
    axis.axis('off')
    return fig


def proposals(distances):
    """The starting orbitals that CAFES proposes after the initial scan of notebook 02."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from cafes_workshop import run_until_idle, runs_dir, study_service

    spec = {
        'name': 'n2-active-orbitals', 'study_mode': 'adaptive', 'system_type': 'molecular',
        'objective': 'Starting orbitals for a picture',
        'base_task': {'atom': 'N 0 0 0; N 0 0 1.1', 'basis': BASIS, 'method': 'hf', 'restricted': True,
                      'solver': {'name': 'fci', 'options': {'total_spin': 0}}},
        'case_design': {'mode': 'grid', 'variables': {'bond_length': list(distances)},
                        'template': {'request_updates': {'atom': 'N 0 0 0; N 0 0 $bond_length'}}},
        'observables': ['energy'],
    }
    with tempfile.TemporaryDirectory() as folder:
        os.environ['PYSCF_AGENT_RUNS_DIR'] = folder
        studies = study_service()
        study_id = studies.prepare_study(spec, work_dir=str(runs_dir()))['study_id']
        decisions = run_until_idle(studies, study_id)['adaptive']['initial_scan_decisions']
    return {d['variables']['bond_length']: np.array(d['active_space_contract']['initial_mo_coeff'])[:, CORE:CORE + 6]
            for d in decisions}


def n2_start():
    distances = (1.6, 1.8)
    found = proposals(distances)
    fig = new_figure(13, 4.7)
    for r, y in zip(distances, (0.5, 0.02)):
        mol = nitrogen(r)
        view, orbitals = scene(mol), found[r]
        two_s = share(mol, orbitals, 'N [23]s')
        box(fig, 0.095, y, 0.9, 0.46, 'other')
        words(fig, 0.047, y + 0.25, f'{r} Å', 16, fontweight='bold')
        ordered = by_direction(mol, orbitals[:, :3]) + by_direction(mol, orbitals[:, 3:])[1:] + [orbitals[:, 5]]
        for column, orbital in enumerate(ordered):
            x = 0.1 + column * 0.149
            draw(fig.add_axes([x, y + 0.08, 0.145, 0.38]), view, orbital)
            words(fig, x + 0.0725, y + 0.045, f'N 2s: {abs(two_s[column]):.2f}', 12.5, fontweight='bold' if two_s[column] > 0.5 else None)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    for name, figure in (('n2_active', n2_active), ('n2_start', n2_start)):
        figure().savefig(output / (name + '.png'), dpi=130)


if __name__ == '__main__':
    main()
