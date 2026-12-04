from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, sqrt

import numpy as np

from dirabo.chem.particles import ForceTotals, ParticleState
from dirabo.chem.types import ChemGlobals as cg
from dirabo.chem.types import ParticleType


@lru_cache(maxsize=32)
def _upper_triangle_indices(particle_count: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(particle_count, 1)


@dataclass(frozen=True)
class CoulombForceModel:
    """Coulombkräfte für Kerne und physikalische Ladungszentren."""

    strength: float = 0.02
    softening: float = 0.12
    bond_axis_stiffness: float = 1.0
    inter_molecular_nucleus_repulsion_factor: float = 1.0
    inter_molecular_nucleus_repulsion_radius: float | None = None

    def __post_init__(self) -> None:
        if not isfinite(self.strength) or self.strength < 0:
            raise ValueError("Die Coulomb-Stärke muss endlich und nicht negativ sein")
        if not isfinite(self.softening) or self.softening <= 0:
            raise ValueError("Der Softening-Abstand muss endlich und positiv sein")
        if not isfinite(self.bond_axis_stiffness) or self.bond_axis_stiffness < 0:
            raise ValueError("Die Steifigkeit der Bindungsausrichtung muss endlich und nicht negativ sein")
        if (
            not isfinite(self.inter_molecular_nucleus_repulsion_factor)
            or self.inter_molecular_nucleus_repulsion_factor < 0
        ):
            raise ValueError("Der Faktor der intermolekularen Kernabstoßung muss endlich und nicht negativ sein")
        if self.inter_molecular_nucleus_repulsion_radius is not None and (
            not isfinite(self.inter_molecular_nucleus_repulsion_radius)
            or self.inter_molecular_nucleus_repulsion_radius <= 0
        ):
            raise ValueError("Der Radius der intermolekularen Kernabstoßung muss positiv sein")

    def calculate(
        self,
        particles: tuple[ParticleState, ...],
        *,
        inter_molecular_bond_forces_enabled: bool = True,
    ) -> ForceTotals:
        particle_count = len(particles)
        particle_ids = tuple(particle.particle_id for particle in particles)
        nucleus_indices = tuple(
            index
            for index, particle in enumerate(particles)
            if particle.particle_type == ParticleType.NUCLEUS
        )
        nucleus_indices_by_atom = {
            particles[index].atom_id: index for index in nucleus_indices
        }
        nucleus_ordinals_by_atom = {
            particles[index].atom_id: ordinal for ordinal, index in enumerate(nucleus_indices)
        }
        nucleus_atom_ids = tuple(particles[index].atom_id for index in nucleus_indices)
        zero = (0.0, 0.0, 0.0)
        if particle_count < 2:
            zeros = {particle_id: zero for particle_id in particle_ids}
            nucleus_zeros = {atom_id: zero for atom_id in nucleus_atom_ids}
            return ForceTotals(zeros, nucleus_zeros, nucleus_zeros.copy())

        atom_count = len(nucleus_indices_by_atom)
        bond_orders: dict[int, int] = {}
        for particle in particles:
            if particle.particle_type != ParticleType.BOND:
                continue
            if len(particle.owner_atom_ids) != 2:
                raise ValueError("Ein Bond-Ladungszentrum muss genau zwei Atomkerne besitzen")
            first_atom, second_atom = sorted(
                nucleus_ordinals_by_atom[atom_id] for atom_id in particle.owner_atom_ids
            )
            key = first_atom * atom_count + second_atom
            bond_orders[key] = bond_orders.get(key, 0) + 1

        first_indices, second_indices = _upper_triangle_indices(particle_count)
        particle_force_values = np.zeros((particle_count, 3), dtype=np.float64)
        nucleus_repulsion_values = np.zeros((particle_count, 3), dtype=np.float64)
        nucleus_charge_values = np.zeros((particle_count, 3), dtype=np.float64)
        softening_squared = self.softening * self.softening

        for first_index, second_index in zip(first_indices, second_indices):
            first = particles[first_index]
            second = particles[second_index]
            first_is_nucleus = first.particle_type == ParticleType.NUCLEUS
            second_is_nucleus = second.particle_type == ParticleType.NUCLEUS
            is_nucleus_pair = first_is_nucleus and second_is_nucleus
            is_nucleus_charge_pair = first_is_nucleus != second_is_nucleus
            inter_molecular = (
                first.molecule_id is not None
                and second.molecule_id is not None
                and first.molecule_id != second.molecule_id
            )

            charge_particle = second if first_is_nucleus else first
            target_nucleus = first if first_is_nucleus else second
            if is_nucleus_charge_pair:
                if not inter_molecular and (
                    charge_particle.bond_id is not None
                    or target_nucleus.atom_id in charge_particle.owner_atom_ids
                ):
                    continue
                if (
                    inter_molecular
                    and charge_particle.bond_id is not None
                    and not inter_molecular_bond_forces_enabled
                ):
                    continue
            elif (
                inter_molecular
                and not inter_molecular_bond_forces_enabled
                and (first.bond_id is not None or second.bond_id is not None)
            ):
                continue

            first_sites = first.interaction_positions or (first.position,)
            second_sites = second.interaction_positions or (second.position,)
            pair_weight = 1.0 / (len(first_sites) * len(second_sites))
            pair_force = np.zeros(3, dtype=np.float64)

            for first_site_index, first_site in enumerate(first_sites):
                for second_site_index, second_site in enumerate(second_sites):
                    displacement = np.asarray(first_site) - np.asarray(second_site)
                    distance_squared = float(np.dot(displacement, displacement))
                    softened_squared = distance_squared + softening_squared
                    multiplier = 1.0

                    if is_nucleus_pair and inter_molecular:
                        if self.inter_molecular_nucleus_repulsion_radius is None:
                            pair_radius = (
                                first.nucleus_repulsion_radius + second.nucleus_repulsion_radius
                            ) / 2
                        else:
                            pair_radius = self.inter_molecular_nucleus_repulsion_radius
                        if not isfinite(pair_radius) or pair_radius <= 0:
                            raise ValueError("Paarweise Kernabstoßungsradien müssen endlich und positiv sein")
                        distance = sqrt(distance_squared)
                        gaussian = np.exp(-np.log(10.0) * (distance / pair_radius) ** 2)
                        multiplier *= 1 + (
                            self.inter_molecular_nucleus_repulsion_factor - 1
                        ) * gaussian

                    if is_nucleus_pair and not inter_molecular:
                        first_atom_index = nucleus_ordinals_by_atom[first.atom_id]
                        second_atom_index = nucleus_ordinals_by_atom[second.atom_id]
                        key = (
                            min(first_atom_index, second_atom_index) * atom_count
                            + max(first_atom_index, second_atom_index)
                        )
                        order = bond_orders.get(key, 0)
                        if order > 1:
                            distance = sqrt(distance_squared)
                            gaussian = np.exp(
                                -np.log(10.0)
                                * (distance / cg.BONDED_NUCLEUS_REPULSION_RADIUS) ** 2
                            )
                            multiplier *= 1 + (order - 1) * gaussian

                    if is_nucleus_charge_pair:
                        source_site_index = (
                            second_site_index if first_is_nucleus else first_site_index
                        )
                        if inter_molecular:
                            bond_length = charge_particle.bond_minimum_length
                            target_radius = target_nucleus.electron_radius
                            if bond_length <= 0:
                                raise ValueError("Die Mindestlänge der Bindung muss positiv sein")
                            if target_radius is not None:
                                if target_radius <= 0:
                                    raise ValueError("Elektronenbahnradius muss positiv sein")
                                cutoff = bond_length + target_radius
                                distance = sqrt(distance_squared)
                                if distance < cutoff:
                                    multiplier *= (distance / cutoff) ** 3
                        elif target_nucleus.nuclear_radius is not None:
                            target_radius = target_nucleus.nuclear_radius
                            if target_radius <= 0:
                                raise ValueError("Kernradien müssen positiv sein")
                            owner_positions = charge_particle.owner_nucleus_positions or (
                                charge_particle.parent_nucleus_position or charge_particle.position,
                            )
                            owner_radii = charge_particle.owner_nuclear_radii or (
                                charge_particle.parent_nuclear_radius,
                            )
                            owner_index = min(source_site_index, len(owner_positions) - 1)
                            owner_radius = owner_radii[owner_index]
                            if owner_radius is not None and owner_radius <= 0:
                                raise ValueError("Kernradien müssen positiv sein")
                            owner_position = owner_positions[owner_index]
                            combined_radius = target_radius + (owner_radius or 0.0)
                            nuclear_distance = np.linalg.norm(
                                np.asarray(target_nucleus.position) - np.asarray(owner_position)
                            )
                            multiplier *= min(
                                1.0,
                                nuclear_distance / (2 * combined_radius),
                            )

                    force_scale = (
                        self.strength
                        * first.charge
                        * second.charge
                        * pair_weight
                        * multiplier
                        / (softened_squared * sqrt(softened_squared))
                    )
                    pair_force += displacement * force_scale

            particle_force_values[first_index] += pair_force
            particle_force_values[second_index] -= pair_force
            if is_nucleus_pair:
                nucleus_repulsion_values[first_index] += pair_force
                nucleus_repulsion_values[second_index] -= pair_force
            elif is_nucleus_charge_pair:
                target_index = first_index if first_is_nucleus else second_index
                nucleus_charge_values[target_index] += pair_force if first_is_nucleus else -pair_force

        if self.bond_axis_stiffness:
            for particle in particles:
                if particle.particle_type != ParticleType.BOND:
                    continue
                first_index, second_index = (
                    nucleus_indices_by_atom[atom_id] for atom_id in particle.owner_atom_ids
                )
                first_atom = particles[first_index]
                second_atom = particles[second_index]
                axis = np.asarray(second_atom.position) - np.asarray(first_atom.position)
                axis_length_squared = float(np.dot(axis, axis))
                if axis_length_squared == 0:
                    continue
                offset = np.asarray(particle.position) - np.asarray(first_atom.position)
                t = float(np.clip(np.dot(offset, axis) / axis_length_squared, 0.0, 1.0))
                closest_point = np.asarray(first_atom.position) + t * axis
                perpendicular = np.asarray(particle.position) - closest_point
                alignment_force = self.bond_axis_stiffness * perpendicular
                nucleus_charge_values[first_index] += (1 - t) * alignment_force
                nucleus_charge_values[second_index] += t * alignment_force

        particle_forces = {
            particle.particle_id: tuple(float(value) for value in particle_force_values[index])
            for index, particle in enumerate(particles)
        }
        nucleus_repulsions = {
            particles[index].atom_id: tuple(float(value) for value in nucleus_repulsion_values[index])
            for index in nucleus_indices
        }
        nucleus_electron_forces = {
            particles[index].atom_id: tuple(float(value) for value in nucleus_charge_values[index])
            for index in nucleus_indices
        }
        return ForceTotals(particle_forces, nucleus_repulsions, nucleus_electron_forces)
