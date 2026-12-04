from __future__ import annotations

from math import cos, isfinite, pi, sin, sqrt
from random import Random, gauss

from .args import CHEM_RENDER_ARGS
from .types import ChemGlobals as cg
from .types import ParticleType
from .math import Vec3, add, length, scale, subtract
from .particles import (
    Atom,
    Bond,
    Electron,
    ElectronPair,
    Molecule,
    PairChargeCenter,
    ParticleState,
)
from .coulomb_force import CoulombForceModel


def _default_force_model() -> CoulombForceModel:
    return CoulombForceModel(
        inter_molecular_nucleus_repulsion_factor=CHEM_RENDER_ARGS.nucleus_repulsion_factor,
        inter_molecular_nucleus_repulsion_radius=CHEM_RENDER_ARGS.nucleus_repulsion_radius,
    )


def _rotate_vector(vector: Vec3, pitch: float, yaw: float) -> Vec3:
    pitch_cos = cos(pitch)
    pitch_sin = sin(pitch)
    pitched = (
        pitch_cos * vector[0] + pitch_sin * vector[2],
        vector[1],
        -pitch_sin * vector[0] + pitch_cos * vector[2],
    )
    yaw_cos = cos(yaw)
    yaw_sin = sin(yaw)
    return (
        yaw_cos * pitched[0] - yaw_sin * pitched[1],
        yaw_sin * pitched[0] + yaw_cos * pitched[1],
        pitched[2],
    )


class MoleculeCluster:
    """Molekülcluster mit Geometrie, Platzierung und Simulationsmethoden."""

    def __init__(
        self,
        molecules: Molecule | tuple[Molecule, ...],
        *,
        force_model: CoulombForceModel | None = None,
        rng: Random | None = None,
    ) -> None:
        self.molecules = (molecules,) if isinstance(molecules, Molecule) else tuple(molecules)
        if not self.molecules or not all(isinstance(molecule, Molecule) for molecule in self.molecules):
            raise ValueError("Mindestens ein Molekül muss simuliert werden")
        self.force_model = _default_force_model() if force_model is None else force_model
        self._rng = Random() if rng is None else rng
        self._bond_lengths: dict[str, float] = {}
        self._refresh_particles()

    @staticmethod
    def _validate_unique_ids(molecules: tuple[Molecule, ...]) -> None:
        atom_ids = [atom.atom_id for molecule in molecules for atom in molecule.atoms]
        if len(atom_ids) != len(set(atom_ids)):
            raise ValueError("Atom-IDs müssen über alle Moleküle hinweg eindeutig sein")

        electron_ids = [
            electron.electron_id
            for molecule in molecules
            for electron in (
                *(electron for bond in molecule.bonds for electron in bond.electrons),
                *(electron for pair in molecule.lone_pairs for electron in pair.electrons),
                *molecule.free_electrons,
            )
        ]
        if len(electron_ids) != len(set(electron_ids)):
            raise ValueError("Elektron-IDs müssen über alle Moleküle hinweg eindeutig sein")

        particle_ids = [*(f"{atom_id}:nucleus" for atom_id in atom_ids), *electron_ids]
        if len(particle_ids) != len(set(particle_ids)):
            raise ValueError("Partikel-IDs müssen über alle Moleküle hinweg eindeutig sein")

        pair_ids = [
            pair_id
            for molecule in molecules
            for pair_id in (
                *(bond.bond_id for bond in molecule.bonds),
                *(pair.pair_id for pair in molecule.lone_pairs),
            )
        ]
        if len(pair_ids) != len(set(pair_ids)):
            raise ValueError("Bindungs- und Elektronenpaar-IDs müssen eindeutig sein")

    def _refresh_particles(self) -> None:
        self._validate_unique_ids(self.molecules)
        self._electrons = tuple(
            electron
            for item in self.molecules
            for electron in (
                *(electron for bond in item.bonds for electron in bond.electrons),
                *(electron for pair in item.lone_pairs for electron in pair.electrons),
                *item.free_electrons,
            )
        )
        paired_electron_ids = {
            electron.electron_id
            for item in self.molecules
            for bond in item.bonds
            for electron in bond.electrons
        }
        paired_electron_ids.update(
            electron.electron_id
            for item in self.molecules
            for pair in item.lone_pairs
            for electron in pair.electrons
        )
        self._free_electrons = tuple(
            electron for electron in self._electrons if electron.electron_id not in paired_electron_ids
        )
        self._atoms = tuple(atom for molecule in self.molecules for atom in molecule.atoms)
        self._atoms_by_id = {atom.atom_id: atom for atom in self._atoms}
        self._bonds = tuple(bond for molecule in self.molecules for bond in molecule.bonds)
        for bond in self._bonds:
            if bond.bond_id not in self._bond_lengths:
                first_atom = self._atoms_by_id[bond.electrons[0].atom_id]
                second_atom = self._atoms_by_id[bond.electrons[1].atom_id]
                bond_length = length(subtract(first_atom.position, second_atom.position))
                if bond_length <= 0:
                    raise ValueError(f"Bindung {bond.bond_id} hat keine positive Anfangslänge")
                self._bond_lengths[bond.bond_id] = bond_length
        self._lone_pairs = tuple(pair for molecule in self.molecules for pair in molecule.lone_pairs)
        self._charge_centers = tuple(
            center
            for molecule in self.molecules
            for center in (
                *(bond.charge_center for bond in molecule.bonds),
                *(pair.charge_center for pair in molecule.lone_pairs),
            )
        )
        self._charge_centers_by_id = {center.particle_id: center for center in self._charge_centers}
        self._bonds_by_charge_center_id = {
            bond.charge_center.particle_id: bond for bond in self._bonds
        }
        self._particle_states = self._calculate_particle_states()
        self._nucleus_particle_states = self._particle_states[: len(self._atoms)]
        self._charge_particle_states = self._particle_states[len(self._atoms) :]

    def _calculate_particle_states(self) -> tuple[ParticleState, ...]:
        molecule_ids_by_atom = {atom.atom_id: id(item) for item in self.molecules for atom in item.atoms}
        particles = [
            ParticleState(
                f"{atom.atom_id}:nucleus",
                atom.atom_id,
                atom.position,
                atom.nuclear_charge,
                ParticleType.NUCLEUS,
                atom.core_mass,
                None,
                None,
                id(item),
                atom.display_radius,
                None,
                None,
                atom.electron_radius,
                nucleus_repulsion_radius=atom.nucleus_repulsion_radius,
            )
            for item in self.molecules
            for atom in item.atoms
        ]
        for center in self._charge_centers:
            owner_atoms = tuple(self._atoms_by_id[atom_id] for atom_id in center.atom_ids)
            center_position = self._charge_center_position(center, owner_atoms)
            bond = self._bonds_by_charge_center_id.get(center.particle_id)
            interaction_positions = (
                self._bond_charge_projection_positions(bond) if bond is not None else (center_position,)
            )
            particles.append(
                ParticleState(
                    center.particle_id,
                    owner_atoms[0].atom_id,
                    center_position,
                    -2.0,
                    ParticleType.BOND if bond is not None else ParticleType.LONE_PAIR,
                    center.mass,
                    bond_id=None if bond is None else bond.bond_id,
                    pair_id=center.pair_id,
                    molecule_id=molecule_ids_by_atom[owner_atoms[0].atom_id],
                    parent_nucleus_position=tuple(
                        sum(atom.position[axis] for atom in owner_atoms) / len(owner_atoms)
                        for axis in range(3)
                    ),
                    parent_nuclear_radius=sum(atom.display_radius for atom in owner_atoms) / len(owner_atoms),
                    electron_radius=sum(atom.electron_radius for atom in owner_atoms) / len(owner_atoms),
                    bond_minimum_length=(
                        cg.BOND_MINIMUM_LENGTH if bond is None else bond.minimum_length
                    ),
                    owner_atom_ids=center.atom_ids,
                    owner_nucleus_positions=tuple(atom.position for atom in owner_atoms),
                    owner_nuclear_radii=tuple(atom.display_radius for atom in owner_atoms),
                    interaction_positions=interaction_positions,
                )
            )
        particles.extend(
            ParticleState(
                electron.electron_id,
                electron.atom_id,
                electron.position,
                electron.charge,
                ParticleType.ELECTRON,
                electron.mass,
                molecule_id=molecule_ids_by_atom[electron.atom_id],
                parent_nucleus_position=self._atoms_by_id[electron.atom_id].position,
                parent_nuclear_radius=self._atoms_by_id[electron.atom_id].display_radius,
                owner_atom_ids=(electron.atom_id,),
                interaction_positions=(electron.position,),
            )
            for electron in self._free_electrons
        )
        particle_ids = [particle.particle_id for particle in particles]
        if len(particle_ids) != len(set(particle_ids)):
            raise ValueError("Partikel-IDs müssen über alle Moleküle hinweg eindeutig sein")
        return tuple(particles)

    def _charge_center_position(self, center: PairChargeCenter, owner_atoms: tuple[Atom, ...]) -> tuple[float, float, float]:
        if not center.initialized:
            center.reset_from_electrons()
        projections = []
        for index, atom in enumerate(owner_atoms):
            relative = subtract(center.position, atom.position)
            relative_length = length(relative)
            if relative_length == 0:
                electron = center.electrons[min(index, len(center.electrons) - 1)]
                relative = electron.direction
                relative_length = length(relative)
            if relative_length == 0:
                raise ValueError(f"Ladungszentrum {center.pair_id} hat keine gültige Bahnausrichtung")
            projections.append(
                add(atom.position, scale(relative, atom.electron_radius / relative_length))
            )
        if len(projections) == 1:
            center.position = projections[0]
            return center.position
        return tuple(
            sum(position[axis] for position in projections) / len(projections)
            for axis in range(3)
        )

    def _bond_charge_projection_positions(self, bond: Bond) -> tuple[tuple[float, float, float], ...]:
        return tuple(
            self._project_from_center(
                bond.charge_center.position,
                self._atoms_by_id[electron.atom_id],
                electron.direction,
            )
            for electron in bond.electrons
        )

    @staticmethod
    def _bond_visual_projection_positions(bond: Bond, atoms_by_id: dict[str, Atom]) -> tuple[Vec3, Vec3]:
        first_electron, second_electron = bond.electrons
        first_atom = atoms_by_id[first_electron.atom_id]
        second_atom = atoms_by_id[second_electron.atom_id]
        axis = subtract(second_atom.position, first_atom.position)
        axis_length = length(axis)
        if axis_length == 0:
            raise ValueError(f"Bindung {bond.bond_id} hat keine gültige Kernachse")
        direction = scale(axis, 1 / axis_length)
        return (
            add(first_atom.position, scale(direction, first_atom.electron_radius)),
            subtract(second_atom.position, scale(direction, second_atom.electron_radius)),
        )

    @staticmethod
    def _project_from_center(
        center_position: tuple[float, float, float],
        atom: Atom,
        fallback_direction: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        relative = subtract(center_position, atom.position)
        relative_length = length(relative)
        if relative_length == 0:
            relative = fallback_direction
            relative_length = length(relative)
        if relative_length == 0:
            raise ValueError(f"Atom {atom.atom_id} hat keine gültige Elektronenbahnausrichtung")
        return add(atom.position, scale(relative, atom.electron_radius / relative_length))

    def initialize_charge_centers(self) -> None:
        for center in self._charge_centers:
            center.reset_from_electrons()
        for pair in self._lone_pairs:
            self._set_lone_pair_visual_positions(pair)
        for bond in self._bonds:
            for electron, position in zip(
                bond.electrons,
                self._bond_visual_projection_positions(bond, self._atoms_by_id),
            ):
                electron.position = position

    def _set_lone_pair_visual_positions(self, pair: ElectronPair) -> None:
        center = pair.charge_center
        owner = self._atoms_by_id[pair.electrons[0].atom_id]
        self._charge_center_position(center, (owner,))
        for electron in pair.electrons:
            relative = subtract(electron.position, center.position)
            if length(relative) == 0:
                relative = electron.direction
            relative_length = length(relative)
            if relative_length == 0:
                raise ValueError(f"Elektron {electron.electron_id} hat keine gültige Darstellungsrichtung")
            electron.position = add(
                center.position,
                scale(
                    relative,
                    owner.electron_radius * cg.LONE_PAIR_VISUAL_RADIUS_FACTOR / relative_length,
                ),
            )

    def update_pair_visual_positions(self, dt: float) -> None:
        for pair in self._lone_pairs:
            center = pair.charge_center
            owner = self._atoms_by_id[pair.electrons[0].atom_id]
            self._charge_center_position(center, (owner,))
            for electron in pair.electrons:
                electron.velocity = add(
                    electron.velocity,
                    self.brownian_velocity_kick(
                        dt,
                        cg.LONE_PAIR_BROWNIAN_VELOCITY_FACTOR,
                    ),
                )
                electron.advance_around(
                    center.position,
                    owner.electron_radius * cg.LONE_PAIR_VISUAL_RADIUS_FACTOR,
                    dt,
                )
        for bond in self._bonds:
            for electron, position in zip(
                bond.electrons,
                self._bond_visual_projection_positions(bond, self._atoms_by_id),
            ):
                electron.position = position

    @property
    def electrons(self) -> tuple[Electron, ...]:
        return self._electrons

    @property
    def atoms(self) -> tuple[Atom, ...]:
        return self._atoms

    @property
    def bonds(self) -> tuple[Bond, ...]:
        return self._bonds

    @property
    def lone_pairs(self) -> tuple[ElectronPair, ...]:
        return self._lone_pairs

    @property
    def particle_states(self) -> tuple[ParticleState, ...]:
        for state, atom in zip(self._nucleus_particle_states, self.atoms):
            state.position = atom.position
            state.nucleus_repulsion_radius = atom.nucleus_repulsion_radius

        for state in self._charge_particle_states:
            center = self._charge_centers_by_id.get(state.particle_id)
            if center is not None:
                owner_atoms = tuple(self._atoms_by_id[atom_id] for atom_id in center.atom_ids)
                bond = self._bonds_by_charge_center_id.get(center.particle_id)
                if bond is None:
                    state.position = self._charge_center_position(center, owner_atoms)
                    state.interaction_positions = (state.position,)
                else:
                    state.interaction_positions = self._bond_charge_projection_positions(bond)
                    state.position = tuple(
                        sum(position[axis] for position in state.interaction_positions)
                        / len(state.interaction_positions)
                        for axis in range(3)
                    )
                state.parent_nucleus_position = tuple(
                    sum(atom.position[axis] for atom in owner_atoms) / len(owner_atoms)
                    for axis in range(3)
                )
                state.parent_nuclear_radius = sum(atom.display_radius for atom in owner_atoms) / len(owner_atoms)
                state.electron_radius = sum(atom.electron_radius for atom in owner_atoms) / len(owner_atoms)
                state.owner_nucleus_positions = tuple(atom.position for atom in owner_atoms)
                state.owner_nuclear_radii = tuple(atom.display_radius for atom in owner_atoms)
                continue
            electron = next(electron for electron in self.electrons if electron.electron_id == state.particle_id)
            parent_atom = self._atoms_by_id[electron.atom_id]
            state.position = electron.position
            state.parent_nucleus_position = parent_atom.position
            state.interaction_positions = (electron.position,)
        return self._particle_states

    @property
    def center(self) -> Vec3:
        return (
            sum(molecule.center[0] for molecule in self.molecules) / len(self.molecules),
            sum(molecule.center[1] for molecule in self.molecules) / len(self.molecules),
            sum(molecule.center[2] for molecule in self.molecules) / len(self.molecules),
        )

    @property
    def size(self) -> float:
        cluster_center = self.center
        return max(length(subtract(molecule.center, cluster_center)) + molecule.radius for molecule in self.molecules)

    @staticmethod
    def placement_radius(atom: Atom) -> float:
        if not isfinite(atom.electron_radius) or atom.electron_radius < 0:
            raise ValueError("Darstellungsradien müssen endlich und nicht negativ sein")
        radius = atom.electron_radius * cg.PLACEMENT_RADIUS_FACTOR
        if not isfinite(radius) or radius < 0:
            raise ValueError("Platzierungsradien müssen endlich und nicht negativ sein")
        return radius

    def _overlaps_at(
        self,
        proposed_center: Vec3,
        new_radii: tuple[float, ...],
        rotated_atom_offsets: tuple[Vec3, ...],
        clearance: float,
    ) -> bool:
        for offset, new_radius in zip(rotated_atom_offsets, new_radii):
            proposed_position = add(proposed_center, offset)
            for existing_atom in self.atoms:
                minimum_distance = new_radius + self.placement_radius(existing_atom) + clearance
                if length(subtract(proposed_position, existing_atom.position)) < minimum_distance:
                    return True
        return False

    def add(self, molecule: Molecule, *, clearance: float = 0.0) -> None:
        """Fügt vor der Visualisierung ein kollisionsfrei platziertes Molekül hinzu."""
        if not isinstance(molecule, Molecule):
            raise TypeError("Es kann nur ein Molekül zum Cluster hinzugefügt werden")
        if not molecule.atoms:
            raise ValueError("Ein Molekül zur Platzierung benötigt mindestens ein Atom")
        molecule_electrons = (
            *(electron for bond in molecule.bonds for electron in bond.electrons),
            *(electron for pair in molecule.lone_pairs for electron in pair.electrons),
            *molecule.free_electrons,
        )
        existing_visuals = any(atom.visual is not None for atom in self.atoms) or any(
            electron.visual is not None for electron in self.electrons
        )
        incoming_visuals = any(atom.visual is not None for atom in molecule.atoms) or any(
            electron.visual is not None for electron in molecule_electrons
        )
        if existing_visuals or incoming_visuals:
            raise RuntimeError("Moleküle können nur vor dem Start der Visualisierung ergänzt werden")
        if not isfinite(clearance) or clearance < 0:
            raise ValueError("Der Platzierungsabstand muss endlich und nicht negativ sein")

        updated_molecules = (*self.molecules, molecule)
        self._validate_unique_ids(updated_molecules)
        molecule_center = molecule.center
        pitch = self._rng.uniform(-pi / 2.0, pi / 2.0)
        yaw = self._rng.uniform(0.0, 2.0 * pi)
        rotated_atom_offsets = tuple(
            _rotate_vector(subtract(atom.position, molecule_center), pitch, yaw) for atom in molecule.atoms
        )
        new_radii = tuple(self.placement_radius(atom) for atom in molecule.atoms)
        existing_radii = tuple(self.placement_radius(atom) for atom in self.atoms)
        maximum_pair_radius = max(new_radii, default=0.0) + max(existing_radii, default=0.0)
        direction_z = self._rng.uniform(-1.0, 1.0)
        direction_angle = self._rng.uniform(0.0, 2.0 * pi)
        direction_xy = sqrt(max(0.0, 1.0 - direction_z * direction_z))
        direction = (
            direction_xy * cos(direction_angle),
            direction_xy * sin(direction_angle),
            direction_z,
        )

        cluster_center = self.center
        distance = self.size + molecule.radius + maximum_pair_radius + clearance + 1e-6
        proposed_center = add(cluster_center, scale(direction, distance))
        for _ in range(32):
            if not self._overlaps_at(
                proposed_center,
                new_radii,
                rotated_atom_offsets,
                clearance,
            ):
                break
            distance = distance * 2.0 + maximum_pair_radius + clearance + 1e-6
            proposed_center = add(cluster_center, scale(direction, distance))
        else:
            raise ValueError("Für das Molekül wurde keine kollisionsfreie Startposition gefunden")

        step = max(maximum_pair_radius / 4.0, distance / cg.PLACEMENT_SEARCH_LIMIT, 1e-3)
        safe_distance = distance
        colliding_distance: float | None = None
        for _ in range(cg.PLACEMENT_SEARCH_LIMIT):
            candidate_distance = max(0.0, safe_distance - step)
            candidate_center = add(cluster_center, scale(direction, candidate_distance))
            if self._overlaps_at(
                candidate_center,
                new_radii,
                rotated_atom_offsets,
                clearance,
            ):
                colliding_distance = candidate_distance
                break
            safe_distance = candidate_distance
            if candidate_distance == 0:
                break

        if colliding_distance is not None:
            for _ in range(48):
                if safe_distance - colliding_distance <= cg.PLACEMENT_SEARCH_TOLERANCE:
                    break
                middle_distance = (safe_distance + colliding_distance) / 2.0
                middle_center = add(cluster_center, scale(direction, middle_distance))
                if self._overlaps_at(
                    middle_center,
                    new_radii,
                    rotated_atom_offsets,
                    clearance,
                ):
                    colliding_distance = middle_distance
                else:
                    safe_distance = middle_distance
            proposed_center = add(cluster_center, scale(direction, safe_distance))

        for atom, offset in zip(molecule.atoms, rotated_atom_offsets):
            atom.position = add(proposed_center, offset)
            atom.velocity = _rotate_vector(atom.velocity, pitch, yaw)
        for electron in molecule_electrons:
            electron.position = add(
                proposed_center,
                _rotate_vector(subtract(electron.position, molecule_center), pitch, yaw),
            )
            electron.velocity = _rotate_vector(electron.velocity, pitch, yaw)
            electron.direction = _rotate_vector(electron.direction, pitch, yaw)
            electron.orbit_normal = _rotate_vector(electron.orbit_normal, pitch, yaw)

        self.molecules = updated_molecules
        self._refresh_particles()

    @staticmethod
    def brownian_velocity_kick(dt: float, velocity_factor: float = 1.0) -> Vec3:
        if dt < 0:
            raise ValueError("Der Simulationszeitschritt darf nicht negativ sein")
        if velocity_factor < 0:
            raise ValueError("Der Brownsche Geschwindigkeitsfaktor darf nicht negativ sein")

        scale_value = cg.BROWNIAN_VELOCITY_AMPLITUDE * velocity_factor * sqrt(dt / cg.DAMPING_REFERENCE_DT)
        return gauss(0.0, scale_value), gauss(0.0, scale_value), gauss(0.0, scale_value)

    def recenter(self, *, remove_com_velocity: bool) -> None:
        total_mass = sum(atom.core_mass for atom in self.atoms) + sum(
            center.mass for center in self._charge_centers
        ) + sum(electron.mass for electron in self._free_electrons)
        if total_mass <= 0:
            raise ValueError("Die Gesamtmasse des Molekülsystems muss positiv sein")

        center_of_mass = (0.0, 0.0, 0.0)
        center_velocity = (0.0, 0.0, 0.0)
        for atom in self.atoms:
            mass_fraction = atom.core_mass / total_mass
            center_of_mass = add(center_of_mass, scale(atom.position, mass_fraction))
            center_velocity = add(center_velocity, scale(atom.velocity, mass_fraction))
        for center in self._charge_centers:
            mass_fraction = center.mass / total_mass
            center_of_mass = add(center_of_mass, scale(center.position, mass_fraction))
            center_velocity = add(center_velocity, scale(center.velocity, mass_fraction))
        for electron in self._free_electrons:
            mass_fraction = electron.mass / total_mass
            center_of_mass = add(center_of_mass, scale(electron.position, mass_fraction))
            center_velocity = add(center_velocity, scale(electron.velocity, mass_fraction))

        for atom in self.atoms:
            atom.position = subtract(atom.position, center_of_mass)
            if remove_com_velocity:
                atom.velocity = subtract(atom.velocity, center_velocity)
        for electron in self.electrons:
            electron.position = subtract(electron.position, center_of_mass)
            if remove_com_velocity:
                electron.velocity = subtract(electron.velocity, center_velocity)
        for center in self._charge_centers:
            center.position = subtract(center.position, center_of_mass)
            if remove_com_velocity:
                center.velocity = subtract(center.velocity, center_velocity)

    def _enforce_fixed_bond_lengths(self) -> None:
        converged = False
        for _ in range(32):
            maximum_error = 0.0
            for bond in self.bonds:
                first_atom = self._atoms_by_id[bond.electrons[0].atom_id]
                second_atom = self._atoms_by_id[bond.electrons[1].atom_id]
                displacement = subtract(second_atom.position, first_atom.position)
                distance = length(displacement)
                if distance == 0:
                    raise ValueError(f"Bindung {bond.bond_id} ist kollabiert")
                target_length = self._bond_lengths[bond.bond_id]
                error = distance - target_length
                maximum_error = max(maximum_error, abs(error))
                direction = scale(displacement, 1 / distance)
                first_inverse_mass = 1 / first_atom.core_mass
                second_inverse_mass = 1 / second_atom.core_mass
                inverse_mass_sum = first_inverse_mass + second_inverse_mass
                correction = scale(direction, error)
                first_atom.position = add(
                    first_atom.position,
                    scale(correction, first_inverse_mass / inverse_mass_sum),
                )
                second_atom.position = subtract(
                    second_atom.position,
                    scale(correction, second_inverse_mass / inverse_mass_sum),
                )
            if maximum_error <= 1e-9:
                converged = True
                break
        if not converged and any(
            abs(
                length(
                    subtract(
                        self._atoms_by_id[bond.electrons[0].atom_id].position,
                        self._atoms_by_id[bond.electrons[1].atom_id].position,
                    )
                )
                - self._bond_lengths[bond.bond_id]
            )
            > 1e-7
            for bond in self.bonds
        ):
            raise RuntimeError("Starre Bindungslängen konnten nicht eingehalten werden")
        self._enforce_bond_radial_velocities()

    def _enforce_bond_radial_velocities(self) -> None:
        for bond in self.bonds:
            first_atom = self._atoms_by_id[bond.electrons[0].atom_id]
            second_atom = self._atoms_by_id[bond.electrons[1].atom_id]
            displacement = subtract(second_atom.position, first_atom.position)
            distance = length(displacement)
            if distance == 0:
                raise ValueError(f"Bindung {bond.bond_id} ist kollabiert")
            direction = scale(displacement, 1 / distance)
            relative_speed = sum(
                (second_atom.velocity[axis] - first_atom.velocity[axis]) * direction[axis]
                for axis in range(3)
            )
            velocity_correction = scale(direction, relative_speed)
            first_inverse_mass = 1 / first_atom.core_mass
            second_inverse_mass = 1 / second_atom.core_mass
            inverse_mass_sum = first_inverse_mass + second_inverse_mass
            first_atom.velocity = add(
                first_atom.velocity,
                scale(velocity_correction, first_inverse_mass / inverse_mass_sum),
            )
            second_atom.velocity = subtract(
                second_atom.velocity,
                scale(velocity_correction, second_inverse_mass / inverse_mass_sum),
            )

    def _orbit_constraint_reactions(
        self,
        forces: dict[str, Vec3],
        atoms_by_id: dict[str, Atom],
    ) -> dict[str, Vec3]:
        reactions = {atom.atom_id: (0.0, 0.0, 0.0) for atom in self.atoms}
        for center in self._charge_centers:
            force = forces[center.particle_id]
            owner_ids = center.atom_ids
            owner_weight = 1.0 / len(owner_ids)
            for atom_id in owner_ids:
                atom = atoms_by_id[atom_id]
                radial = subtract(center.position, atom.position)
                radial_length = length(radial)
                if radial_length == 0:
                    continue
                direction = scale(radial, 1 / radial_length)
                radial_force = sum(force[axis] * direction[axis] for axis in range(3))
                reactions[atom_id] = add(
                    reactions[atom_id],
                    scale(direction, radial_force * owner_weight),
                )
        return reactions

    def integrate(
        self,
        dt: float,
        *,
        inter_molecular_bond_forces_enabled: bool = True,
    ) -> None:
        if not isfinite(dt) or dt < 0:
            raise ValueError("Der Simulationszeitschritt muss endlich und nicht negativ sein")
        atoms_by_id = {atom.atom_id: atom for atom in self.atoms}
        for center in self._charge_centers:
            if not center.initialized:
                center.reset_from_electrons()
        current_totals = self.force_model.calculate(
            self.particle_states,
            inter_molecular_bond_forces_enabled=inter_molecular_bond_forces_enabled,
        )
        current_forces = current_totals.particle_forces
        reactions_by_atom = self._orbit_constraint_reactions(current_forces, atoms_by_id)

        for atom in self.atoms:
            applied_force = add(
                add(
                    scale(
                        current_totals.nucleus_repulsions[atom.atom_id],
                        cg.NUCLEUS_REPULSION_FACTOR,
                    ),
                    current_totals.nucleus_electron_forces[atom.atom_id],
                ),
                reactions_by_atom[atom.atom_id],
            )
            atom.velocity = add(atom.velocity, scale(applied_force, dt / (2 * atom.core_mass)))
            atom.position = add(atom.position, scale(atom.velocity, dt))
        self._enforce_fixed_bond_lengths()

        for center in self._charge_centers:
            force = current_forces[center.particle_id]
            if center.mass <= 0:
                raise ValueError(f"Ladungszentrum {center.pair_id} benötigt eine positive Masse")
            center.velocity = add(center.velocity, scale(force, dt / (2 * center.mass)))
            center.position = add(center.position, scale(center.velocity, dt))
            if len(center.atom_ids) == 1:
                atom = atoms_by_id[center.atom_ids[0]]
                relative_position = subtract(center.position, atom.position)
                relative_length = length(relative_position)
                if relative_length == 0:
                    relative_position = center.electrons[0].direction
                    relative_length = length(relative_position)
                if relative_length == 0:
                    raise ValueError(f"Ladungszentrum {center.pair_id} liegt im Atomkern")
                orbit_direction = scale(relative_position, 1 / relative_length)
                center.position = add(atom.position, scale(orbit_direction, atom.electron_radius))
                relative_velocity = subtract(center.velocity, atom.velocity)
                center.velocity = add(
                    atom.velocity,
                    subtract(
                        relative_velocity,
                        scale(orbit_direction, sum(
                            relative_velocity[axis] * orbit_direction[axis] for axis in range(3)
                        )),
                    ),
                )

        for electron in self._free_electrons:
            atom = atoms_by_id[electron.atom_id]
            electron.advance(atom, current_forces[electron.electron_id], dt)

        next_totals = self.force_model.calculate(
            self.particle_states,
            inter_molecular_bond_forces_enabled=inter_molecular_bond_forces_enabled,
        )
        next_forces = next_totals.particle_forces
        next_reactions_by_atom = self._orbit_constraint_reactions(next_forces, atoms_by_id)
        for atom in self.atoms:
            next_force = add(
                add(
                    scale(
                        next_totals.nucleus_repulsions[atom.atom_id],
                        cg.NUCLEUS_REPULSION_FACTOR,
                    ),
                    next_totals.nucleus_electron_forces[atom.atom_id],
                ),
                next_reactions_by_atom[atom.atom_id],
            )
            atom.velocity = add(atom.velocity, scale(next_force, dt / (2 * atom.core_mass)))
            atom.velocity = scale(
                add(atom.velocity, self.brownian_velocity_kick(dt)),
                cg.DAMPING_FACTOR ** (dt / cg.DAMPING_REFERENCE_DT),
            )
        self._enforce_bond_radial_velocities()
        for center in self._charge_centers:
            force = next_forces[center.particle_id]
            center.velocity = scale(
                add(center.velocity, scale(force, dt / (2 * center.mass))),
                cg.DAMPING_FACTOR ** (dt / cg.DAMPING_REFERENCE_DT),
            )
        for electron in self._free_electrons:
            atom = atoms_by_id[electron.atom_id]
            electron.complete_step(atom, next_forces[electron.electron_id], dt)
            electron.velocity = scale(
                electron.velocity,
                cg.DAMPING_FACTOR ** (dt / cg.DAMPING_REFERENCE_DT),
            )

        self.recenter(remove_com_velocity=True)
        self.update_pair_visual_positions(dt)
