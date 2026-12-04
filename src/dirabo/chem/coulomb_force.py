from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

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
        nucleus_ordinals = np.full(particle_count, -1, dtype=np.intp)
        nucleus_ordinals[np.asarray(nucleus_indices, dtype=np.intp)] = np.arange(
            len(nucleus_indices),
            dtype=np.intp,
        )
        nucleus_atom_ids = tuple(particles[index].atom_id for index in nucleus_indices)
        zero = (0.0, 0.0, 0.0)
        if particle_count < 2:
            zeros = {particle_id: zero for particle_id in particle_ids}
            nucleus_zeros = {atom_id: zero for atom_id in nucleus_atom_ids}
            return ForceTotals(zeros, nucleus_zeros, nucleus_zeros.copy())

        atom_count = len(nucleus_indices)
        bond_orders: dict[int, int] = {}
        for particle in particles:
            if particle.particle_type != ParticleType.BOND:
                continue
            if len(particle.owner_atom_ids) != 2:
                raise ValueError("Ein Bond-Ladungszentrum muss genau zwei Atomkerne besitzen")
            first_atom, second_atom = sorted(
                nucleus_ordinals_by_atom[atom_id] for atom_id in particle.owner_atom_ids
            )
            atom_pair_key = first_atom * atom_count + second_atom
            bond_orders[atom_pair_key] = bond_orders.get(atom_pair_key, 0) + 1

        interaction_sites = tuple(
            particle.interaction_positions or (particle.position,)
            for particle in particles
        )
        site_counts = np.fromiter(
            (len(sites) for sites in interaction_sites),
            dtype=np.intp,
            count=particle_count,
        )
        maximum_site_count = int(np.max(site_counts))
        site_positions = np.empty((particle_count, maximum_site_count, 3), dtype=np.float64)
        owner_site_positions = np.empty_like(site_positions)
        owner_site_radii = np.full(
            (particle_count, maximum_site_count),
            np.nan,
            dtype=np.float64,
        )
        for particle_index, (particle, sites) in enumerate(zip(particles, interaction_sites)):
            owner_positions = particle.owner_nucleus_positions or (
                particle.parent_nucleus_position or particle.position,
            )
            owner_radii = particle.owner_nuclear_radii or (
                particle.parent_nuclear_radius,
            )
            for site_index in range(maximum_site_count):
                site_positions[particle_index, site_index] = sites[
                    min(site_index, len(sites) - 1)
                ]
                owner_index = min(site_index, len(owner_positions) - 1)
                owner_site_positions[particle_index, site_index] = owner_positions[owner_index]
                owner_radius = owner_radii[min(site_index, len(owner_radii) - 1)]
                if owner_radius is not None:
                    owner_site_radii[particle_index, site_index] = owner_radius

        positions = np.asarray([particle.position for particle in particles], dtype=np.float64)
        charges = np.fromiter(
            (particle.charge for particle in particles),
            dtype=np.float64,
            count=particle_count,
        )
        is_nucleus = np.fromiter(
            (particle.particle_type == ParticleType.NUCLEUS for particle in particles),
            dtype=np.bool_,
            count=particle_count,
        )
        has_bond_id = np.fromiter(
            (particle.bond_id is not None for particle in particles),
            dtype=np.bool_,
            count=particle_count,
        )
        has_molecule_id = np.fromiter(
            (particle.molecule_id is not None for particle in particles),
            dtype=np.bool_,
            count=particle_count,
        )
        molecule_ids = np.fromiter(
            (0 if particle.molecule_id is None else particle.molecule_id for particle in particles),
            dtype=np.int64,
            count=particle_count,
        )
        nuclear_radii = np.asarray(
            [
                np.nan if particle.nuclear_radius is None else particle.nuclear_radius
                for particle in particles
            ],
            dtype=np.float64,
        )
        electron_radii = np.asarray(
            [
                np.nan if particle.electron_radius is None else particle.electron_radius
                for particle in particles
            ],
            dtype=np.float64,
        )
        nucleus_repulsion_radii = np.fromiter(
            (particle.nucleus_repulsion_radius for particle in particles),
            dtype=np.float64,
            count=particle_count,
        )
        bond_minimum_lengths = np.fromiter(
            (particle.bond_minimum_length for particle in particles),
            dtype=np.float64,
            count=particle_count,
        )
        owner_atom_mask = np.zeros((particle_count, atom_count), dtype=np.bool_)
        for particle_index, particle in enumerate(particles):
            for atom_id in particle.owner_atom_ids:
                owner_ordinal = nucleus_ordinals_by_atom.get(atom_id)
                if owner_ordinal is not None:
                    owner_atom_mask[particle_index, owner_ordinal] = True

        first_indices, second_indices = _upper_triangle_indices(particle_count)
        pair_count = len(first_indices)
        first_is_nucleus = is_nucleus[first_indices]
        second_is_nucleus = is_nucleus[second_indices]
        is_nucleus_pair = first_is_nucleus & second_is_nucleus
        is_nucleus_charge_pair = first_is_nucleus != second_is_nucleus
        inter_molecular = (
            has_molecule_id[first_indices]
            & has_molecule_id[second_indices]
            & (molecule_ids[first_indices] != molecule_ids[second_indices])
        )
        charge_particle_indices = np.where(first_is_nucleus, second_indices, first_indices)
        target_nucleus_indices = np.where(first_is_nucleus, first_indices, second_indices)
        active_pairs = np.ones(pair_count, dtype=np.bool_)

        nucleus_charge_pair_indices = np.flatnonzero(is_nucleus_charge_pair)
        if nucleus_charge_pair_indices.size:
            charge_indices = charge_particle_indices[nucleus_charge_pair_indices]
            target_indices = target_nucleus_indices[nucleus_charge_pair_indices]
            target_ordinals = nucleus_ordinals[target_indices]
            charge_owns_target = owner_atom_mask[charge_indices, target_ordinals]
            skip_nucleus_charge = (
                ~inter_molecular[nucleus_charge_pair_indices]
                & (has_bond_id[charge_indices] | charge_owns_target)
            ) | (
                inter_molecular[nucleus_charge_pair_indices]
                & has_bond_id[charge_indices]
                & (not inter_molecular_bond_forces_enabled)
            )
            active_pairs[nucleus_charge_pair_indices[skip_nucleus_charge]] = False

        if not inter_molecular_bond_forces_enabled:
            other_pair_indices = np.flatnonzero(~is_nucleus_charge_pair)
            skip_other_pairs = inter_molecular[other_pair_indices] & (
                has_bond_id[first_indices[other_pair_indices]]
                | has_bond_id[second_indices[other_pair_indices]]
            )
            active_pairs[other_pair_indices[skip_other_pairs]] = False

        pair_bond_orders = np.zeros(pair_count, dtype=np.intp)
        intramolecular_nucleus_pair_indices = np.flatnonzero(
            is_nucleus_pair & ~inter_molecular
        )
        if intramolecular_nucleus_pair_indices.size and bond_orders:
            first_ordinals = nucleus_ordinals[first_indices[intramolecular_nucleus_pair_indices]]
            second_ordinals = nucleus_ordinals[second_indices[intramolecular_nucleus_pair_indices]]
            atom_pair_keys = (
                np.minimum(first_ordinals, second_ordinals) * atom_count
                + np.maximum(first_ordinals, second_ordinals)
            )
            sorted_bond_pair_keys = np.asarray(sorted(bond_orders), dtype=np.intp)
            sorted_bond_orders = np.fromiter(
                (bond_orders[key] for key in sorted_bond_pair_keys),
                dtype=np.intp,
                count=len(sorted_bond_pair_keys),
            )
            bond_order_locations = np.searchsorted(sorted_bond_pair_keys, atom_pair_keys)
            matching_bond_pairs = bond_order_locations < len(sorted_bond_pair_keys)
            matching_indices = np.flatnonzero(matching_bond_pairs)
            matching_bond_pairs[matching_indices] = (
                sorted_bond_pair_keys[bond_order_locations[matching_indices]]
                == atom_pair_keys[matching_indices]
            )
            pair_bond_orders[intramolecular_nucleus_pair_indices[matching_bond_pairs]] = (
                sorted_bond_orders[bond_order_locations[matching_bond_pairs]]
            )

        pair_site_weights = 1.0 / (
            site_counts[first_indices] * site_counts[second_indices]
        )
        pair_force_values = np.zeros((pair_count, 3), dtype=np.float64)
        softening_squared = self.softening * self.softening

        for first_site_index in range(maximum_site_count):
            first_site_present = site_counts[first_indices] > first_site_index
            for second_site_index in range(maximum_site_count):
                active_site_indices = np.flatnonzero(
                    active_pairs
                    & first_site_present
                    & (site_counts[second_indices] > second_site_index)
                )
                if not active_site_indices.size:
                    continue

                first_pair_indices = first_indices[active_site_indices]
                second_pair_indices = second_indices[active_site_indices]
                displacement = (
                    site_positions[first_pair_indices, first_site_index]
                    - site_positions[second_pair_indices, second_site_index]
                )
                distance_squared = np.einsum("ij,ij->i", displacement, displacement)
                softened_squared = distance_squared + softening_squared
                multiplier = np.ones(len(active_site_indices), dtype=np.float64)

                active_nucleus_pair = is_nucleus_pair[active_site_indices]
                active_nucleus_charge_pair = is_nucleus_charge_pair[active_site_indices]
                active_inter_molecular = inter_molecular[active_site_indices]
                active_first_is_nucleus = first_is_nucleus[active_site_indices]

                inter_nucleus_mask = active_nucleus_pair & active_inter_molecular
                if np.any(inter_nucleus_mask):
                    pair_radius = (
                        (
                            nucleus_repulsion_radii[first_pair_indices[inter_nucleus_mask]]
                            + nucleus_repulsion_radii[second_pair_indices[inter_nucleus_mask]]
                        )
                        / 2
                        if self.inter_molecular_nucleus_repulsion_radius is None
                        else np.full(
                            np.count_nonzero(inter_nucleus_mask),
                            self.inter_molecular_nucleus_repulsion_radius,
                            dtype=np.float64,
                        )
                    )
                    if np.any(~np.isfinite(pair_radius)) or np.any(pair_radius <= 0):
                        raise ValueError(
                            "Paarweise Kernabstoßungsradien müssen endlich und positiv sein"
                        )
                    distance = np.sqrt(distance_squared[inter_nucleus_mask])
                    gaussian = np.exp(-np.log(10.0) * (distance / pair_radius) ** 2)
                    multiplier[inter_nucleus_mask] *= 1 + (
                        self.inter_molecular_nucleus_repulsion_factor - 1
                    ) * gaussian

                bonded_nucleus_mask = (
                    active_nucleus_pair
                    & ~active_inter_molecular
                    & (pair_bond_orders[active_site_indices] > 1)
                )
                if np.any(bonded_nucleus_mask):
                    order = pair_bond_orders[active_site_indices[bonded_nucleus_mask]]
                    distance = np.sqrt(distance_squared[bonded_nucleus_mask])
                    gaussian = np.exp(
                        -np.log(10.0)
                        * (distance / cg.BONDED_NUCLEUS_REPULSION_RADIUS) ** 2
                    )
                    multiplier[bonded_nucleus_mask] *= 1 + (order - 1) * gaussian

                active_charge_indices = charge_particle_indices[active_site_indices]
                active_target_indices = target_nucleus_indices[active_site_indices]
                source_site_indices = np.where(
                    active_first_is_nucleus,
                    second_site_index,
                    first_site_index,
                )
                inter_charge_mask = active_nucleus_charge_pair & active_inter_molecular
                if np.any(inter_charge_mask):
                    source_indices = active_charge_indices[inter_charge_mask]
                    target_indices = active_target_indices[inter_charge_mask]
                    bond_lengths = bond_minimum_lengths[source_indices]
                    target_radii = electron_radii[target_indices]
                    if np.any(bond_lengths <= 0):
                        raise ValueError("Die Mindestlänge der Bindung muss positiv sein")
                    has_target_radius = ~np.isnan(target_radii)
                    if np.any(target_radii[has_target_radius] <= 0):
                        raise ValueError("Elektronenbahnradius muss positiv sein")
                    cutoff_radii = bond_lengths + np.where(
                        has_target_radius,
                        target_radii,
                        0.0,
                    )
                    distances = np.sqrt(distance_squared[inter_charge_mask])
                    taper = has_target_radius & (distances < cutoff_radii)
                    factors = np.ones(len(distances), dtype=np.float64)
                    factors[taper] = (distances[taper] / cutoff_radii[taper]) ** 3
                    multiplier[inter_charge_mask] *= factors

                intramolecular_charge_mask = (
                    active_nucleus_charge_pair
                    & ~active_inter_molecular
                    & ~np.isnan(nuclear_radii[active_target_indices])
                )
                if np.any(intramolecular_charge_mask):
                    source_indices = active_charge_indices[intramolecular_charge_mask]
                    target_indices = active_target_indices[intramolecular_charge_mask]
                    target_radii = nuclear_radii[target_indices]
                    if np.any(target_radii <= 0):
                        raise ValueError("Kernradien müssen positiv sein")
                    source_site_indices_for_radius = source_site_indices[
                        intramolecular_charge_mask
                    ]
                    owner_radii = owner_site_radii[
                        source_indices,
                        source_site_indices_for_radius,
                    ]
                    has_owner_radius = ~np.isnan(owner_radii)
                    if np.any(owner_radii[has_owner_radius] <= 0):
                        raise ValueError("Kernradien müssen positiv sein")
                    owner_positions = owner_site_positions[
                        source_indices,
                        source_site_indices_for_radius,
                    ]
                    radius_displacement = positions[target_indices] - owner_positions
                    nuclear_distance = np.sqrt(
                        np.einsum("ij,ij->i", radius_displacement, radius_displacement)
                    )
                    combined_radii = target_radii + np.where(
                        has_owner_radius,
                        owner_radii,
                        0.0,
                    )
                    multiplier[intramolecular_charge_mask] *= np.minimum(
                        1.0,
                        nuclear_distance / (2 * combined_radii),
                    )

                force_scales = (
                    self.strength
                    * charges[first_pair_indices]
                    * charges[second_pair_indices]
                    * pair_site_weights[active_site_indices]
                    * multiplier
                    / (softened_squared * np.sqrt(softened_squared))
                )
                pair_force_values[active_site_indices] += (
                    displacement * force_scales[:, np.newaxis]
                )

        particle_force_values = np.zeros((particle_count, 3), dtype=np.float64)
        np.add.at(particle_force_values, first_indices, pair_force_values)
        np.add.at(particle_force_values, second_indices, -pair_force_values)

        nucleus_repulsion_values = np.zeros((particle_count, 3), dtype=np.float64)
        nucleus_pair_indices = np.flatnonzero(is_nucleus_pair)
        np.add.at(
            nucleus_repulsion_values,
            first_indices[nucleus_pair_indices],
            pair_force_values[nucleus_pair_indices],
        )
        np.add.at(
            nucleus_repulsion_values,
            second_indices[nucleus_pair_indices],
            -pair_force_values[nucleus_pair_indices],
        )

        nucleus_charge_values = np.zeros((particle_count, 3), dtype=np.float64)
        if nucleus_charge_pair_indices.size:
            target_forces = np.where(
                first_is_nucleus[nucleus_charge_pair_indices, np.newaxis],
                pair_force_values[nucleus_charge_pair_indices],
                -pair_force_values[nucleus_charge_pair_indices],
            )
            np.add.at(
                nucleus_charge_values,
                target_nucleus_indices[nucleus_charge_pair_indices],
                target_forces,
            )

        if self.bond_axis_stiffness:
            bond_indices = np.fromiter(
                (
                    index
                    for index, particle in enumerate(particles)
                    if particle.particle_type == ParticleType.BOND
                ),
                dtype=np.intp,
            )
            if bond_indices.size:
                first_bond_nuclei = np.fromiter(
                    (
                        nucleus_indices_by_atom[particles[index].owner_atom_ids[0]]
                        for index in bond_indices
                    ),
                    dtype=np.intp,
                    count=len(bond_indices),
                )
                second_bond_nuclei = np.fromiter(
                    (
                        nucleus_indices_by_atom[particles[index].owner_atom_ids[1]]
                        for index in bond_indices
                    ),
                    dtype=np.intp,
                    count=len(bond_indices),
                )
                axes = positions[second_bond_nuclei] - positions[first_bond_nuclei]
                axis_lengths_squared = np.einsum("ij,ij->i", axes, axes)
                valid_axes = axis_lengths_squared > 0
                if np.any(valid_axes):
                    bond_indices = bond_indices[valid_axes]
                    first_bond_nuclei = first_bond_nuclei[valid_axes]
                    second_bond_nuclei = second_bond_nuclei[valid_axes]
                    axes = axes[valid_axes]
                    axis_lengths_squared = axis_lengths_squared[valid_axes]
                    offsets = positions[bond_indices] - positions[first_bond_nuclei]
                    parameters = np.clip(
                        np.einsum("ij,ij->i", offsets, axes) / axis_lengths_squared,
                        0.0,
                        1.0,
                    )
                    perpendiculars = offsets - parameters[:, np.newaxis] * axes
                    alignment_forces = self.bond_axis_stiffness * perpendiculars
                    np.add.at(
                        nucleus_charge_values,
                        first_bond_nuclei,
                        (1 - parameters)[:, np.newaxis] * alignment_forces,
                    )
                    np.add.at(
                        nucleus_charge_values,
                        second_bond_nuclei,
                        parameters[:, np.newaxis] * alignment_forces,
                    )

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
