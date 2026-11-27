from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

import numpy as np


from dirabo.chem.args import CHEM_RENDER_ARGS
from dirabo.chem.types import ChemGlobals as cg
from dirabo.chem.types import ParticleType
from dirabo.chem.particles import ParticleState, ForceTotals


@lru_cache(maxsize=32)
def _upper_triangle_indices(particle_count: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(particle_count, 1)


@dataclass(frozen=True)
class CoulombForceModel:
    """Coulomb-Wechselwirkungen in skalierten Visualisierungseinheiten.

    Der Faktor für intermolekulare Kernabstoßung skaliert nur Kern-Kern-Kräfte
    zwischen verschiedenen Molekülen; intramolekulare Kräfte bleiben unverändert.
    Bei gebundenen Atompaaren wird die Abstoßung für jede zusätzliche Bindung
    gaußförmig bis zum entsprechenden Vielfachen verstärkt.
    Der Exzess über den normalen Coulomb-Faktor klingt gaußförmig ab; der
    Radius bezeichnet den Abstand, bei dem noch 10 % dieses Exzesses anliegen.
    """

    strength: float = 0.02
    softening: float = 0.12
    pair_target_length: float = cg.BOND_MINIMUM_LENGTH
    pair_length_stiffness: float = 1.0
    inter_molecular_nucleus_repulsion_factor: float = 1.0
    inter_molecular_nucleus_repulsion_radius: float | None = None

    def __post_init__(self) -> None:
        if self.strength < 0:
            raise ValueError("Die Coulomb-Stärke darf nicht negativ sein")
        if self.softening <= 0:
            raise ValueError("Der Softening-Abstand muss positiv sein")
        if self.pair_target_length <= 0:
            raise ValueError("Die Ziel-Paarlänge muss positiv sein")
        if self.pair_length_stiffness < 0:
            raise ValueError("Die Steifigkeit der Paarlänge darf nicht negativ sein")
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
        """Berechnet die Coulomb-Kräfte zwischen allen Partikeln."""

        """ich möchte das Refaktorisieren, um die Berechnung der Kräfte in Blöcke
          zu unterteilen, die jeweils bestimmte Aufgaben erfüllen. Dies erleichtert 
          das Verständnis und die Wartung des Codes.

            Für dein konkretes Refactoring würde ich anschließend sogar noch einen Schritt weitergehen und Block 2 aufspalten in:

            2A Partikelattribute
            2B Bindungsordnungserkennung
            2C Radienparameter

            und Block 7 nochmals in:

            7A intermolekulare Elektron-Kern-Korrektur
            7B intramolekulare Elektron-Kern-Korrektur

            Denn genau dort liegen später sehr wahrscheinlich die Änderungen für dein neues Modell mit:

            LonePairCenter(charge=-2)
            Render-Elektronen ohne externe Kräfte
            Elektronenbewegung nur auf Elektronenbahnen
            keine Federkopplung physikalischer Elektronenpaare.          
        """

        # ==========================================================
        # BLOCK 1
        # BASISDATEN + EARLY EXIT
        # ==========================================================

        particle_count = len(particles)
        particle_ids = tuple(particle.particle_id for particle in particles)
        nucleus_indices = np.fromiter(
            (index for index, particle in enumerate(particles) if particle.particle_type == ParticleType.NUCLEUS),
            dtype=np.intp,
        )
        nucleus_atom_ids = tuple(particles[index].atom_id for index in nucleus_indices)
        if particle_count < 2:
            zero_forces = {particle_id: (0.0, 0.0, 0.0) for particle_id in particle_ids}
            zero_nucleus_forces = {atom_id: (0.0, 0.0, 0.0) for atom_id in nucleus_atom_ids}
            return ForceTotals(zero_forces, zero_nucleus_forces, zero_nucleus_forces.copy())

        # ==========================================================
        # BLOCK 2
        # PARTIKELATTRIBUTE + BINDUNGSORDNUNGEN AUFBAUEN
        #
        # Ergebnis:
        #  positions
        #  charges
        #  atom_indices
        #  molecule_indices
        #  bond_orders_by_atom_pair
        #  Radien
        # ==========================================================

        positions = np.asarray([particle.position for particle in particles], dtype=np.float64)
        charges = np.asarray([particle.charge for particle in particles], dtype=np.float64)
        is_electron = np.fromiter(
            (particle.particle_type == ParticleType.ELECTRON for particle in particles),
            dtype=np.bool_,
            count=particle_count,
        )
        is_bonded_pair = np.fromiter(
            (
                particle.particle_type == ParticleType.ELECTRON and particle.bond_id is not None
                for particle in particles
            ),
            dtype=np.bool_,
            count=particle_count,
        )
        atom_ids = tuple(particle.atom_id for particle in particles)
        molecule_ids = tuple(particle.molecule_id for particle in particles)
        bond_ids = tuple(particle.bond_id for particle in particles)
        pair_ids = tuple(particle.pair_id for particle in particles)

        atom_index_by_id = {atom_id: index for index, atom_id in enumerate(atom_ids)}
        atom_indices = np.fromiter((atom_index_by_id[atom_id] for atom_id in atom_ids), dtype=np.intp)
        bonded_atoms_by_bond_id: dict[str, set[int]] = {}
        for index, bond_id in enumerate(bond_ids):
            if is_electron[index] and bond_id is not None:
                bonded_atoms_by_bond_id.setdefault(bond_id, set()).add(atom_indices[index])
        atom_count = len(atom_index_by_id)
        bond_orders_by_atom_pair: dict[int, int] = {}
        for bonded_atom_indices in bonded_atoms_by_bond_id.values():
            if len(bonded_atom_indices) != 2:
                raise ValueError("Eine Bindung muss genau zwei Atome verbinden")
            first_atom_index, second_atom_index = sorted(bonded_atom_indices)
            atom_pair_key = first_atom_index * atom_count + second_atom_index
            bond_orders_by_atom_pair[atom_pair_key] = bond_orders_by_atom_pair.get(atom_pair_key, 0) + 1

        molecule_indices = np.fromiter(
            (-1 if molecule_id is None else molecule_id for molecule_id in molecule_ids),
            dtype=np.int64,
        )
        nuclear_radii = np.asarray(
            [np.nan if particle.nuclear_radius is None else particle.nuclear_radius for particle in particles],
            dtype=np.float64,
        )
        electron_radii = np.asarray(
            [np.nan if particle.electron_radius is None else particle.electron_radius for particle in particles],
            dtype=np.float64,
        )
        parent_nuclear_radii = np.asarray(
            [
                np.nan if particle.parent_nuclear_radius is None else particle.parent_nuclear_radius
                for particle in particles
            ],
            dtype=np.float64,
        )
        nucleus_repulsion_radii = np.asarray(
            [particle.nucleus_repulsion_radius for particle in particles],
            dtype=np.float64,
        )
        parent_nucleus_positions = np.asarray(
            [
                particle.position if particle.parent_nucleus_position is None else particle.parent_nucleus_position
                for particle in particles
            ],
            dtype=np.float64,
        )
        bond_minimum_lengths = np.fromiter(
            (particle.bond_minimum_length for particle in particles),
            dtype=np.float64,
            count=particle_count,
        )

        # ==========================================================
        # BLOCK 3
        # PARTIKELPAARE ERZEUGEN UND KLASSIFIZIEREN
        #
        # Ergebnis:
        #  is_electron_nucleus
        #  is_nucleus_nucleus
        #  is_inter_molecular
        #  active_pairs
        # ==========================================================

        first_indices, second_indices = _upper_triangle_indices(particle_count)
        first_is_electron = is_electron[first_indices]
        second_is_electron = is_electron[second_indices]
        is_electron_nucleus = first_is_electron != second_is_electron
        is_nucleus_nucleus = ~first_is_electron & ~second_is_electron
        first_molecule_indices = molecule_indices[first_indices]
        second_molecule_indices = molecule_indices[second_indices]
        is_inter_molecular = (
            (first_molecule_indices >= 0)
            & (second_molecule_indices >= 0)
            & (first_molecule_indices != second_molecule_indices)
        )
        electron_indices = np.where(first_is_electron, first_indices, second_indices)
        electron_is_bonded = np.fromiter(
            (bond_ids[index] is not None for index in electron_indices),
            dtype=np.bool_,
            count=len(first_indices),
        )
        same_atom = atom_indices[first_indices] == atom_indices[second_indices]
        skip_electron_nucleus = is_electron_nucleus & (
            (~is_inter_molecular & (electron_is_bonded | same_atom))
            | (is_inter_molecular & electron_is_bonded & (not inter_molecular_bond_forces_enabled))
        )
        active_pairs = ~skip_electron_nucleus

        # ==========================================================
        # BLOCK 4
        # REINE COULOMB-VORBERECHNUNG
        #
        # Ergebnis:
        #  displacements
        #  distances_squared
        #  force_scales
        # ==========================================================

        displacements = positions[first_indices] - positions[second_indices]
        distances_squared = np.einsum("ij,ij->i", displacements, displacements)
        softening_squared = self.softening * self.softening
        softened_distances_squared = distances_squared + softening_squared
        charge_products = charges[first_indices] * charges[second_indices]
        force_scales = (
            self.strength * charge_products / (softened_distances_squared * np.sqrt(softened_distances_squared))
        )

        # ==========================================================
        # BLOCK 5
        # INTERMOLEKULARE KERNABSTOSSUNG
        # ==========================================================

        inter_molecular_nucleus_pairs = is_nucleus_nucleus & is_inter_molecular
        inter_molecular_nucleus_pair_indices = np.flatnonzero(inter_molecular_nucleus_pairs)
        if inter_molecular_nucleus_pair_indices.size:
            first_nucleus_indices = first_indices[inter_molecular_nucleus_pair_indices]
            second_nucleus_indices = second_indices[inter_molecular_nucleus_pair_indices]
            if self.inter_molecular_nucleus_repulsion_radius is None:
                pair_radii = (
                    nucleus_repulsion_radii[first_nucleus_indices] + nucleus_repulsion_radii[second_nucleus_indices]
                ) / 2.0
            else:
                pair_radii = np.full(
                    inter_molecular_nucleus_pair_indices.size,
                    self.inter_molecular_nucleus_repulsion_radius,
                    dtype=np.float64,
                )
            if np.any(~np.isfinite(pair_radii)) or np.any(pair_radii <= 0):
                raise ValueError("Paarweise Kernabstoßungsradien müssen endlich und positiv sein")

            pair_distances = np.sqrt(distances_squared[inter_molecular_nucleus_pair_indices])
            normalized_distances = pair_distances / pair_radii
            gaussian = np.exp(-np.log(10.0) * normalized_distances**2)
            multipliers = 1.0 + (self.inter_molecular_nucleus_repulsion_factor - 1.0) * gaussian
            force_scales[inter_molecular_nucleus_pair_indices] *= multipliers

        # ==========================================================
        # BLOCK 6
        # BINDUNGSORDNUNGSKORREKTUR
        #
        # Einfachbindung
        # Doppelbindung
        # Dreifachbindung
        # ==========================================================

        nucleus_pair_indices = np.flatnonzero(is_nucleus_nucleus & ~is_inter_molecular)
        if nucleus_pair_indices.size and bond_orders_by_atom_pair:
            first_atom_indices = atom_indices[first_indices[nucleus_pair_indices]]
            second_atom_indices = atom_indices[second_indices[nucleus_pair_indices]]
            atom_pair_keys = np.minimum(first_atom_indices, second_atom_indices) * atom_count + np.maximum(
                first_atom_indices, second_atom_indices
            )
            sorted_bond_pair_keys = np.asarray(sorted(bond_orders_by_atom_pair), dtype=np.intp)
            sorted_bond_orders = np.fromiter(
                (bond_orders_by_atom_pair[key] for key in sorted_bond_pair_keys),
                dtype=np.intp,
                count=len(sorted_bond_pair_keys),
            )
            bond_order_locations = np.searchsorted(sorted_bond_pair_keys, atom_pair_keys)
            matching_bond_pairs = bond_order_locations < len(sorted_bond_pair_keys)
            matching_indices = np.flatnonzero(matching_bond_pairs)
            matching_bond_pairs[matching_indices] = (
                sorted_bond_pair_keys[bond_order_locations[matching_indices]] == atom_pair_keys[matching_indices]
            )
            bond_orders = np.zeros(len(nucleus_pair_indices), dtype=np.intp)
            bond_orders[matching_bond_pairs] = sorted_bond_orders[bond_order_locations[matching_bond_pairs]]
            bonded_pair_mask = bond_orders > 0
            bonded_pair_indices = nucleus_pair_indices[bonded_pair_mask]
            if bonded_pair_indices.size:
                pair_distances = np.sqrt(distances_squared[bonded_pair_indices])
                gaussian = np.exp(-np.log(10.0) * (pair_distances / cg.BONDED_NUCLEUS_REPULSION_RADIUS) ** 2)
                multipliers = 1.0 + (bond_orders[bonded_pair_mask] - 1.0) * gaussian
                force_scales[bonded_pair_indices] *= multipliers

        # ==========================================================
        # BLOCK 7
        # RADIUSMODELL
        #
        # Elektron-Kern-Kräfte modifizieren
        #
        # WICHTIG FÜR DIE NEUE MODELLIERUNG
        # ==========================================================

        electron_nucleus_pair_indices = np.flatnonzero(is_electron_nucleus & active_pairs)
        radius_factors = np.ones(len(first_indices), dtype=np.float64)
        if electron_nucleus_pair_indices.size:
            target_indices = np.where(
                first_is_electron[electron_nucleus_pair_indices],
                second_indices[electron_nucleus_pair_indices],
                first_indices[electron_nucleus_pair_indices],
            )
            source_electron_indices = electron_indices[electron_nucleus_pair_indices]
            inter_pair_mask = is_inter_molecular[electron_nucleus_pair_indices]

            if np.any(inter_pair_mask):
                pair_indices = electron_nucleus_pair_indices[inter_pair_mask]
                target_indices_for_pairs = target_indices[inter_pair_mask]
                source_indices_for_pairs = source_electron_indices[inter_pair_mask]
                bond_minimum_lengths_for_pairs = bond_minimum_lengths[source_indices_for_pairs]
                target_electron_radii = electron_radii[target_indices_for_pairs]
                if np.any(bond_minimum_lengths_for_pairs <= 0):
                    raise ValueError("Die Mindestlänge der Bindung muss positiv sein")
                has_target_radius = ~np.isnan(target_electron_radii)
                if np.any(target_electron_radii[has_target_radius] <= 0):
                    raise ValueError("Elektronenbahnradius muss positiv sein")

                cutoff_radii = bond_minimum_lengths_for_pairs + np.where(
                    has_target_radius,
                    target_electron_radii,
                    0.0,
                )
                pair_distances = np.sqrt(distances_squared[pair_indices])
                taper_mask = has_target_radius & (pair_distances < cutoff_radii)
                factors = np.ones(len(pair_indices), dtype=np.float64)
                factors[taper_mask] = (pair_distances[taper_mask] / cutoff_radii[taper_mask]) ** 3
                radius_factors[pair_indices] = factors

            if np.any(~inter_pair_mask):
                pair_indices = electron_nucleus_pair_indices[~inter_pair_mask]
                target_indices_for_pairs = target_indices[~inter_pair_mask]
                source_indices_for_pairs = source_electron_indices[~inter_pair_mask]
                target_nuclear_radii_for_pairs = nuclear_radii[target_indices_for_pairs]
                parent_nuclear_radii_for_pairs = parent_nuclear_radii[source_indices_for_pairs]
                has_target_radius = ~np.isnan(target_nuclear_radii_for_pairs)
                if np.any(target_nuclear_radii_for_pairs[has_target_radius] <= 0) or np.any(
                    parent_nuclear_radii_for_pairs[has_target_radius & ~np.isnan(parent_nuclear_radii_for_pairs)] <= 0
                ):
                    raise ValueError("Kernradien müssen positiv sein")

                source_parent_positions = parent_nucleus_positions[source_indices_for_pairs]
                radius_displacements = positions[target_indices_for_pairs] - source_parent_positions
                radius_distances = np.sqrt(np.einsum("ij,ij->i", radius_displacements, radius_displacements))
                combined_radii = target_nuclear_radii_for_pairs + np.where(
                    np.isnan(parent_nuclear_radii_for_pairs),
                    0.0,
                    parent_nuclear_radii_for_pairs,
                )
                factors = np.ones(len(pair_indices), dtype=np.float64)
                factors[has_target_radius] = np.minimum(
                    1.0,
                    radius_distances[has_target_radius] / (2 * combined_radii[has_target_radius]),
                )
                radius_factors[pair_indices] = factors

        # ==========================================================
        # BLOCK 8
        # MODIFIKATOREN ANWENDEN
        # ==========================================================

        force_scales[is_electron_nucleus] *= radius_factors[is_electron_nucleus]
        force_scales[~active_pairs] = 0.0
        pair_forces = displacements * force_scales[:, np.newaxis]

        # ==========================================================
        # BLOCK 9
        # GESAMTKRÄFTE ALLER PARTIKEL AUFSUMMIEREN
        # ==========================================================

        particle_force_values = np.zeros((particle_count, 3), dtype=np.float64)
        np.add.at(particle_force_values, first_indices, pair_forces)
        np.add.at(particle_force_values, second_indices, -pair_forces)
        # ==========================================================
        # BLOCK 10
        # KERN-KERN-KRÄFTE EXTRAHIEREN
        # ==========================================================

        nucleus_repulsion_values = np.zeros((particle_count, 3), dtype=np.float64)
        nucleus_nucleus_pair_indices = np.flatnonzero(is_nucleus_nucleus)
        np.add.at(
            nucleus_repulsion_values,
            first_indices[nucleus_nucleus_pair_indices],
            pair_forces[nucleus_nucleus_pair_indices],
        )
        np.add.at(
            nucleus_repulsion_values,
            second_indices[nucleus_nucleus_pair_indices],
            -pair_forces[nucleus_nucleus_pair_indices],
        )

        # ==========================================================
        # BLOCK 11
        # KERN-ELEKTRON-KRÄFTE EXTRAHIEREN
        # ==========================================================

        nucleus_electron_values = np.zeros((particle_count, 3), dtype=np.float64)
        if electron_nucleus_pair_indices.size:
            target_nucleus_indices = target_indices
            target_forces = np.where(
                first_is_electron[electron_nucleus_pair_indices, np.newaxis],
                -pair_forces[electron_nucleus_pair_indices],
                pair_forces[electron_nucleus_pair_indices],
            )
            np.add.at(nucleus_electron_values, target_nucleus_indices, target_forces)
            nucleus_indices_by_atom = {particles[index].atom_id: index for index in nucleus_indices}
            owner_nucleus_indices = np.fromiter(
                (nucleus_indices_by_atom[atom_ids[index]] for index in source_electron_indices),
                dtype=np.intp,
                count=len(source_electron_indices),
            )
            np.add.at(nucleus_electron_values, owner_nucleus_indices, -target_forces)

        # ==========================================================
        # BLOCK 12
        # ELEKTRONENPAARE SAMMELN
        #
        # spätere Federkopplungen
        # ==========================================================

        paired_electrons: dict[str, list[int]] = {}

        if CHEM_RENDER_ARGS.lone_pair_length_constraint:
            for index, pair_id in enumerate(pair_ids):
                if is_electron[index] and pair_id is not None:
                    paired_electrons.setdefault(pair_id, []).append(index)
        else:
            for index, pair_id in enumerate(pair_ids):
                if is_bonded_pair[index] and pair_id is not None:
                    paired_electrons.setdefault(pair_id, []).append(index)

        for pair_indices in paired_electrons.values():
            if len(pair_indices) != 2:
                raise ValueError("Eine Bindung oder ein Elektronenpaar muss genau zwei Elektronen enthalten")

        # ==========================================================
        # BLOCK 13
        # ELEKTRONENPAAR-FEDERN
        #
        # HOOKE:
        # F = -k * x
        #
        # DIESER BLOCK WIRD WAHRSCHEINLICH BEI DEINER
        # NEUEN LONE-PAIR-MODELLIERUNG ENTFERNBAR
        # ==========================================================

        if paired_electrons:
            pair_first_indices = np.fromiter(
                (indices[0] for indices in paired_electrons.values()),
                dtype=np.intp,
            )
            pair_second_indices = np.fromiter(
                (indices[1] for indices in paired_electrons.values()),
                dtype=np.intp,
            )
            pair_displacements = positions[pair_first_indices] - positions[pair_second_indices]
            pair_distances = np.linalg.norm(pair_displacements, axis=1)
            nonzero_pairs = pair_distances > 0
            pair_first_indices = pair_first_indices[nonzero_pairs]
            pair_second_indices = pair_second_indices[nonzero_pairs]
            pair_displacements = pair_displacements[nonzero_pairs]
            pair_distances = pair_distances[nonzero_pairs]
            deviations = pair_distances - self.pair_target_length
            pair_force_values = (-self.pair_length_stiffness * deviations / pair_distances)[
                :, np.newaxis
            ] * pair_displacements
            np.add.at(particle_force_values, pair_first_indices, pair_force_values)
            np.add.at(particle_force_values, pair_second_indices, -pair_force_values)

        # ==========================================================
        # BLOCK 14
        # RÜCKGABE OBJEKTE ERZEUGEN
        # ==========================================================

        particle_forces = {
            particle_id: tuple(float(component) for component in particle_force_values[index])
            for index, particle_id in enumerate(particle_ids)
        }
        nucleus_repulsions = {
            particles[index].atom_id: tuple(float(component) for component in nucleus_repulsion_values[index])
            for index in nucleus_indices
        }
        nucleus_electron_forces = {
            particles[index].atom_id: tuple(float(component) for component in nucleus_electron_values[index])
            for index in nucleus_indices
        }
        return ForceTotals(particle_forces, nucleus_repulsions, nucleus_electron_forces)
