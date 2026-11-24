from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from math import isfinite, sqrt
from typing import Any

import numpy as np

from .math import (
    Vec3,
    add,
    cross,
    direction_towards,
    dot,
    length,
    remove_radial_velocity,
    scale,
    subtract,
)
from dirabo.chem.types import ChemGlobals as cg


@dataclass
class Atom:
    """Ein Atom mit eindeutiger ID und einem Radius für seine Elektronenbahnen."""

    atom_id: str
    element: str
    position: Vec3
    nuclear_charge: float
    core_mass: float
    electron_radius: float
    display_radius: float
    nucleus_repulsion_radius: float = 5.0
    velocity: Vec3 = field(default=(0.0, 0.0, 0.0), init=False)
    visual: Any = field(default=None, init=False, repr=False, compare=False)
    normal_display_radius: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isfinite(self.nucleus_repulsion_radius) or self.nucleus_repulsion_radius <= 0:
            raise ValueError("Der Kernabstoßungsradius muss endlich und positiv sein")


@dataclass
class NuclearTrace:
    positions: deque[Vec3]
    visual: Any
    marker_visuals: list[tuple[Any, Any]] = field(default_factory=list)
    next_marker_slot: int = 0


@dataclass
class Electron:
    electron_id: str
    atom_id: str
    direction: Vec3
    orbit_direction: float = 1.0
    initial_orbit_speed: float = 0.48
    charge: float = -1.0
    mass: float = 1.0
    bond_id: str | None = None
    orbit_normal: Vec3 = (0.0, 0.0, 1.0)
    display_radius: float = cg.ELECTRON_DISPLAY_RADIUS
    position: Vec3 = field(default=(0.0, 0.0, 0.0), init=False)
    velocity: Vec3 = field(default=(0.0, 0.0, 0.0), init=False)
    visual: Any = field(default=None, init=False, repr=False, compare=False)

    def initialize(self, atom: Atom) -> None:
        if atom.atom_id != self.atom_id:
            raise ValueError(f"Elektron {self.electron_id} gehört nicht zu Atom {atom.atom_id}")

        direction_length = length(self.direction)
        normal_length = length(self.orbit_normal)
        if direction_length == 0 or normal_length == 0:
            raise ValueError(f"Elektron {self.electron_id} hat keine gültige Richtung")
        u = scale(self.direction, 1 / direction_length)
        normal = scale(self.orbit_normal, 1 / normal_length)
        normal_component = dot(normal, u)
        normal = subtract(normal, scale(u, normal_component))
        normal_length = length(normal)
        if normal_length == 0:
            raise ValueError(f"Elektron {self.electron_id} hat eine ungültige Bahnebene")
        normal = scale(normal, 1 / normal_length)
        tangent = scale(cross(normal, u), self.orbit_direction)
        self.position = add(atom.position, scale(u, atom.electron_radius))
        self.velocity = scale(tangent, self.initial_orbit_speed)

    def advance(self, atom: Atom, force: Vec3, dt: float) -> None:
        acceleration = scale(force, 1 / self.mass)
        half_step_velocity = add(self.velocity, scale(acceleration, dt / 2))
        unconstrained_position = add(self.position, scale(half_step_velocity, dt))
        relative_position = subtract(unconstrained_position, atom.position)
        relative_length = length(relative_position)
        if relative_length == 0:
            relative_position = subtract(self.position, atom.position)
            relative_length = length(relative_position)
        if relative_length == 0:
            raise ValueError(f"Elektron {self.electron_id} liegt im Atomkern")

        orbit_direction = scale(relative_position, 1 / relative_length)
        self.position = add(atom.position, scale(orbit_direction, atom.electron_radius))
        relative_velocity = subtract(half_step_velocity, atom.velocity)
        self.velocity = add(
            atom.velocity,
            remove_radial_velocity(relative_velocity, orbit_direction),
        )

    def complete_step(self, atom: Atom, force: Vec3, dt: float) -> None:
        acceleration = scale(force, 1 / self.mass)
        relative_velocity = subtract(self.velocity, atom.velocity)
        velocity = add(relative_velocity, scale(acceleration, dt / 2))
        orbit_direction = subtract(self.position, atom.position)
        orbit_direction = scale(orbit_direction, 1 / length(orbit_direction))
        self.velocity = add(
            atom.velocity,
            remove_radial_velocity(velocity, orbit_direction),
        )


@dataclass
class ElectronPair:
    pair_id: str
    electrons: tuple[Electron, Electron]
    visual: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(self.electrons) != 2:
            raise ValueError(f"Elektronenpaar {self.pair_id} muss genau zwei Elektronen enthalten")
        if self.electrons[0].electron_id == self.electrons[1].electron_id:
            raise ValueError(f"Elektronenpaar {self.pair_id} enthält ein Elektron doppelt")


@dataclass
class Bond:
    bond_id: str
    electrons: tuple[Electron, Electron]
    minimum_length: float = 3
    visual: Any = field(default=None, init=False, repr=False, compare=False)
    atom_connection_visual: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        ElectronPair(self.bond_id, self.electrons)
        if self.minimum_length <= 0:
            raise ValueError("Die Mindestlänge einer Bindung muss positiv sein")
        if self.electrons[0].atom_id == self.electrons[1].atom_id:
            raise ValueError(f"Bindung {self.bond_id} muss Elektronen aus zwei Atomen verbinden")
        if any(electron.bond_id != self.bond_id for electron in self.electrons):
            raise ValueError(f"Beide Elektronen müssen auf Bindung {self.bond_id} verweisen")


def create_bond(
    bond_id: str,
    first_atom: Atom,
    second_atom: Atom,
    *,
    electron_ids: tuple[str, str] | None = None,
    electron_z_offsets: tuple[float, float] = (-0.12, 0.12),
    orbit_directions: tuple[float, float] = (1.0, -1.0),
    electron_direction_offsets: tuple[Vec3, Vec3] = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
) -> Bond:
    """Erzeugt eine Bindung mit je einem Elektron an beiden Atomkernen."""
    first_electron_id, second_electron_id = (f"{bond_id}:e1", f"{bond_id}:e2") if electron_ids is None else electron_ids
    first_z_offset, second_z_offset = electron_z_offsets
    first_orbit_direction, second_orbit_direction = orbit_directions
    first_direction_offset, second_direction_offset = electron_direction_offsets

    return Bond(
        bond_id,
        (
            Electron(
                first_electron_id,
                first_atom.atom_id,
                add(
                    direction_towards(
                        first_atom.position,
                        second_atom.position,
                        first_z_offset,
                    ),
                    first_direction_offset,
                ),
                bond_id=bond_id,
                orbit_direction=first_orbit_direction,
            ),
            Electron(
                second_electron_id,
                second_atom.atom_id,
                add(
                    direction_towards(
                        second_atom.position,
                        first_atom.position,
                        second_z_offset,
                    ),
                    second_direction_offset,
                ),
                bond_id=bond_id,
                orbit_direction=second_orbit_direction,
            ),
        ),
    )


@dataclass
class ParticleState:
    particle_id: str
    atom_id: str
    position: Vec3
    charge: float
    particle_type: str
    mass: float
    bond_id: str | None = None
    pair_id: str | None = None
    molecule_id: int | None = None
    nuclear_radius: float | None = None
    parent_nucleus_position: Vec3 | None = None
    parent_nuclear_radius: float | None = None
    electron_radius: float | None = None
    bond_minimum_length: float = cg.BOND_MINIMUM_LENGTH
    nucleus_repulsion_radius: float = 5.0


@dataclass(frozen=True)
class ForceTotals:
    particle_forces: dict[str, Vec3]
    nucleus_repulsions: dict[str, Vec3]
    nucleus_electron_forces: dict[str, Vec3]


def _nuclear_radius_force_factor(
    distance: float,
    first_radius: float | None,
    second_radius: float | None = None,
) -> float:
    if first_radius is None:
        return 1.0
    if first_radius <= 0 or (second_radius is not None and second_radius <= 0):
        raise ValueError("Kernradien müssen positiv sein")
    combined_radius = first_radius + (second_radius or 0.0)
    return min(1.0, distance / (2 * combined_radius))


def _inter_molecular_nuclear_force_factor(
    distance: float,
    bond_minimum_length: float,
    target_electron_radius: float | None,
) -> float:
    if bond_minimum_length <= 0:
        raise ValueError("Die Mindestlänge der Bindung muss positiv sein")
    if target_electron_radius is None:
        return 1.0
    if target_electron_radius <= 0:
        raise ValueError("Elektronenbahnradius muss positiv sein")
    cutoff_radius = bond_minimum_length + target_electron_radius
    if distance >= cutoff_radius:
        return 1.0
    return (distance / cutoff_radius) ** 3


def _nuclear_electron_coulomb_force(
    nucleus: ParticleState,
    electron: ParticleState,
    strength: float,
    softening_squared: float,
    *,
    inter_molecular: bool = False,
) -> Vec3:
    displacement = subtract(nucleus.position, electron.position)
    distance_squared = dot(displacement, displacement)
    distance = sqrt(distance_squared)
    if electron.parent_nucleus_position is None:
        radius_distance = distance
    else:
        radius_distance = length(subtract(nucleus.position, electron.parent_nucleus_position))
    softened_distance_squared = distance_squared + softening_squared
    radius_factor = (
        _inter_molecular_nuclear_force_factor(
            distance,
            electron.bond_minimum_length,
            nucleus.electron_radius,
        )
        if inter_molecular
        else _nuclear_radius_force_factor(
            radius_distance,
            nucleus.nuclear_radius,
            electron.parent_nuclear_radius,
        )
    )
    scale_value = (
        strength
        * nucleus.charge
        * electron.charge
        / (softened_distance_squared * sqrt(softened_distance_squared))
        * radius_factor
    )
    return scale(displacement, scale_value)


@dataclass
class Molecule:
    name: str
    atoms: tuple[Atom, ...]
    bonds: tuple[Bond, ...]
    lone_pairs: tuple[ElectronPair, ...]
    free_electrons: tuple[Electron, ...] = ()

    def __post_init__(self) -> None:
        if not self.atoms:
            raise ValueError("Ein Molekül benötigt mindestens ein Atom")
        atom_ids = [atom.atom_id for atom in self.atoms]
        if len(atom_ids) != len(set(atom_ids)):
            raise ValueError("Jedes Atom benötigt eine eindeutige ID")

        bond_ids = [bond.bond_id for bond in self.bonds]
        if len(bond_ids) != len(set(bond_ids)):
            raise ValueError("Jede Bindung benötigt eine eindeutige ID")

        known_atom_ids = set(atom_ids)
        known_bond_ids = set(bond_ids)
        bonded_electrons = [electron for bond in self.bonds for electron in bond.electrons]
        lone_pair_electrons = [electron for pair in self.lone_pairs for electron in pair.electrons]
        all_electrons = (*bonded_electrons, *lone_pair_electrons, *self.free_electrons)

        electron_ids = [electron.electron_id for electron in all_electrons]
        if len(electron_ids) != len(set(electron_ids)):
            raise ValueError("Ein Elektron darf nur einmal im Molekül vorkommen")

        for electron in all_electrons:
            if electron.atom_id not in known_atom_ids:
                raise ValueError(
                    f"Elektron {electron.electron_id} verweist auf unbekanntes Atom " f"{electron.atom_id}"
                )
            if electron.bond_id is not None and electron.bond_id not in known_bond_ids:
                raise ValueError(
                    f"Elektron {electron.electron_id} verweist auf unbekannte Bindung " f"{electron.bond_id}"
                )

        for pair in self.lone_pairs:
            if any(electron.bond_id is not None for electron in pair.electrons):
                raise ValueError(f"Freies Elektronenpaar {pair.pair_id} darf nicht gebunden sein")
            if pair.electrons[0].atom_id != pair.electrons[1].atom_id:
                raise ValueError(f"Freies Elektronenpaar {pair.pair_id} muss zu einem Atom gehören")

        if any(electron.bond_id is not None for electron in self.free_electrons):
            raise ValueError("Ein freies Elektron darf keine Bindungs-ID haben")

        if len(bonded_electrons) != sum(electron.bond_id is not None for electron in all_electrons):
            raise ValueError("Bindungs-IDs und Elektronen der Bindungen stimmen nicht überein")

    @property
    def center(self) -> Vec3:
        return (
            sum(atom.position[0] for atom in self.atoms) / len(self.atoms),
            sum(atom.position[1] for atom in self.atoms) / len(self.atoms),
            sum(atom.position[2] for atom in self.atoms) / len(self.atoms),
        )

    @property
    def radius(self) -> float:
        molecule_center = self.center
        return max(length(subtract(atom.position, molecule_center)) + atom.electron_radius for atom in self.atoms)


def _interaction_type(first: ParticleState, second: ParticleState) -> str:
    first_is_electron = first.particle_type == "electron"
    second_is_electron = second.particle_type == "electron"
    if first_is_electron and second_is_electron:
        return "electron-electron"
    if not first_is_electron and not second_is_electron:
        return "nucleus-nucleus"
    return "electron-nucleus"
