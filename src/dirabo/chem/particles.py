from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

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
from dirabo.chem.types import ParticleType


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

    def advance_around(self, center: Vec3, orbit_radius: float, dt: float) -> None:
        relative_position = subtract(self.position, center)
        relative_length = length(relative_position)
        if relative_length == 0:
            relative_position = self.direction
            relative_length = length(relative_position)
        if relative_length == 0:
            raise ValueError(f"Elektron {self.electron_id} hat keine gültige Darstellungsrichtung")

        orbit_direction = scale(relative_position, 1 / relative_length)
        tangent_velocity = remove_radial_velocity(self.velocity, orbit_direction)
        next_position = add(self.position, scale(tangent_velocity, dt))
        next_relative_position = subtract(next_position, center)
        next_relative_length = length(next_relative_position)
        if next_relative_length == 0:
            next_relative_position = orbit_direction
            next_relative_length = 1.0
        next_direction = scale(next_relative_position, 1 / next_relative_length)
        self.position = add(center, scale(next_direction, orbit_radius))
        self.velocity = remove_radial_velocity(tangent_velocity, next_direction)


@dataclass
class ElectronPair:
    pair_id: str
    electrons: tuple[Electron, Electron]
    visual: Any = field(default=None, init=False, repr=False, compare=False)
    charge_center: PairChargeCenter = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(self.electrons) != 2:
            raise ValueError(f"Elektronenpaar {self.pair_id} muss genau zwei Elektronen enthalten")
        if self.electrons[0].electron_id == self.electrons[1].electron_id:
            raise ValueError(f"Elektronenpaar {self.pair_id} enthält ein Elektron doppelt")
        self.charge_center = PairChargeCenter(self.pair_id, self.electrons)


@dataclass
class PairChargeCenter:
    pair_id: str
    electrons: tuple[Electron, Electron]
    position: Vec3 = field(init=False)
    velocity: Vec3 = field(init=False)
    initialized: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.position = tuple(
            sum(electron.position[axis] for electron in self.electrons) / 2
            for axis in range(3)
        )
        self.velocity = tuple(
            sum(electron.velocity[axis] for electron in self.electrons) / 2
            for axis in range(3)
        )

    @property
    def particle_id(self) -> str:
        return f"{self.pair_id}:charge"

    @property
    def atom_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(electron.atom_id for electron in self.electrons))

    @property
    def mass(self) -> float:
        return sum(electron.mass for electron in self.electrons)

    def reset_from_electrons(self) -> None:
        self.position = tuple(
            sum(electron.position[axis] for electron in self.electrons) / 2
            for axis in range(3)
        )
        self.velocity = tuple(
            sum(electron.velocity[axis] for electron in self.electrons) / 2
            for axis in range(3)
        )
        self.initialized = True


@dataclass
class Bond:
    bond_id: str
    electrons: tuple[Electron, Electron]
    minimum_length: float = 3
    visual: Any = field(default=None, init=False, repr=False, compare=False)
    atom_connection_visual: Any = field(default=None, init=False, repr=False, compare=False)
    charge_center: PairChargeCenter = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        ElectronPair(self.bond_id, self.electrons)
        if self.minimum_length <= 0:
            raise ValueError("Die Mindestlänge einer Bindung muss positiv sein")
        if self.electrons[0].atom_id == self.electrons[1].atom_id:
            raise ValueError(f"Bindung {self.bond_id} muss Elektronen aus zwei Atomen verbinden")
        if any(electron.bond_id != self.bond_id for electron in self.electrons):
            raise ValueError(f"Beide Elektronen müssen auf Bindung {self.bond_id} verweisen")
        self.charge_center = PairChargeCenter(self.bond_id, self.electrons)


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
    particle_type: ParticleType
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
    owner_atom_ids: tuple[str, ...] = ()
    owner_nucleus_positions: tuple[Vec3, ...] = ()
    owner_nuclear_radii: tuple[float | None, ...] = ()
    interaction_positions: tuple[Vec3, ...] = ()


@dataclass(frozen=True)
class ForceTotals:
    particle_forces: dict[str, Vec3]
    nucleus_repulsions: dict[str, Vec3]
    nucleus_electron_forces: dict[str, Vec3]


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
