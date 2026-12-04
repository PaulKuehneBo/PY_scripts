import unittest

from dirabo.chem.math import length, subtract
from dirabo.chem.molecule_cluster import MoleculeCluster
from dirabo.chem.types import ChemGlobals
from dirabo.chem.water import create_water_molecule


class ChargeCenterModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.molecule = create_water_molecule("charge-center-test")
        self.cluster = MoleculeCluster(self.molecule)
        self.atoms_by_id = {atom.atom_id: atom for atom in self.cluster.atoms}
        for electron in self.cluster.electrons:
            electron.initialize(self.atoms_by_id[electron.atom_id])
        self.cluster.initialize_charge_centers()

    def test_pairs_are_single_physical_minus_two_charges(self) -> None:
        states = self.cluster.particle_states
        charge_states = [
            state for state in states if state.particle_type.value in {"bond", "lone_pair"}
        ]

        self.assertEqual(len(states), len(self.cluster.atoms) + len(self.molecule.bonds) + len(self.molecule.lone_pairs))
        self.assertEqual(len(charge_states), len(self.molecule.bonds) + len(self.molecule.lone_pairs))
        self.assertTrue(all(state.charge == -2.0 for state in charge_states))
        self.assertTrue(
            all(
                electron.electron_id not in {state.particle_id for state in states}
                for electron in self.cluster.electrons
            )
        )

    def test_bond_electrons_are_projections_and_lone_pair_markers_orbit_center(self) -> None:
        for bond in self.cluster.bonds:
            for electron in bond.electrons:
                atom = self.atoms_by_id[electron.atom_id]
                self.assertAlmostEqual(
                    length(subtract(electron.position, atom.position)),
                    atom.electron_radius,
                )

        for pair in self.cluster.lone_pairs:
            for electron in pair.electrons:
                owner = self.atoms_by_id[pair.electrons[0].atom_id]
                self.assertAlmostEqual(
                    length(subtract(electron.position, pair.charge_center.position)),
                    owner.electron_radius * ChemGlobals.LONE_PAIR_VISUAL_RADIUS_FACTOR,
                )

    def test_lone_pair_markers_remain_connected_without_affecting_physics(self) -> None:
        pair = self.cluster.lone_pairs[0]
        owner = self.atoms_by_id[pair.electrons[0].atom_id]
        forces_before = self.cluster.force_model.calculate(
            self.cluster.particle_states
        ).particle_forces

        self.cluster.update_pair_visual_positions(0.01)

        self.assertGreater(
            length(subtract(pair.electrons[0].position, pair.electrons[1].position)),
            0.0,
        )
        for electron in pair.electrons:
            self.assertAlmostEqual(
                length(subtract(electron.position, pair.charge_center.position)),
                owner.electron_radius * ChemGlobals.LONE_PAIR_VISUAL_RADIUS_FACTOR,
            )
        forces_after = self.cluster.force_model.calculate(
            self.cluster.particle_states
        ).particle_forces
        for particle_id, expected_force in forces_before.items():
            for actual, expected in zip(forces_after[particle_id], expected_force):
                self.assertAlmostEqual(actual, expected)

    def test_bond_visual_electrons_stay_on_the_bond_facing_sides(self) -> None:
        bond = self.cluster.bonds[0]
        bond.charge_center.position = (-100.0, -100.0, -100.0)

        self.cluster.update_pair_visual_positions(0.0)

        first_electron, second_electron = bond.electrons
        first_atom = self.atoms_by_id[first_electron.atom_id]
        second_atom = self.atoms_by_id[second_electron.atom_id]
        axis = subtract(second_atom.position, first_atom.position)
        axis_length = length(axis)
        direction = tuple(value / axis_length for value in axis)
        self.assertAlmostEqual(
            length(subtract(first_electron.position, first_atom.position)),
            first_atom.electron_radius,
        )
        self.assertAlmostEqual(
            length(subtract(second_electron.position, second_atom.position)),
            second_atom.electron_radius,
        )
        self.assertGreater(
            sum(
                (first_electron.position[axis_index] - first_atom.position[axis_index])
                * direction[axis_index]
                for axis_index in range(3)
            ),
            0.0,
        )
        self.assertLess(
            sum(
                (second_electron.position[axis_index] - second_atom.position[axis_index])
                * direction[axis_index]
                for axis_index in range(3)
            ),
            0.0,
        )

    def test_orbit_constraints_hold_after_integration(self) -> None:
        self.cluster.integrate(0.01)

        for pair in self.cluster.lone_pairs:
            owner = self.atoms_by_id[pair.electrons[0].atom_id]
            self.assertAlmostEqual(
                length(subtract(pair.charge_center.position, owner.position)),
                owner.electron_radius,
            )
            for electron in pair.electrons:
                self.assertAlmostEqual(
                    length(subtract(electron.position, pair.charge_center.position)),
                    owner.electron_radius * ChemGlobals.LONE_PAIR_VISUAL_RADIUS_FACTOR,
                )
        for bond in self.cluster.bonds:
            for electron in bond.electrons:
                owner = self.atoms_by_id[electron.atom_id]
                self.assertAlmostEqual(
                    length(subtract(electron.position, owner.position)),
                    owner.electron_radius,
                )

    def test_projected_lone_pair_positions_are_reused_on_later_steps(self) -> None:
        for _ in range(20):
            self.cluster.integrate(0.01)
            for pair in self.cluster.lone_pairs:
                owner = self.atoms_by_id[pair.electrons[0].atom_id]
                expected_radius = (
                    owner.electron_radius * ChemGlobals.LONE_PAIR_VISUAL_RADIUS_FACTOR
                )
                for electron in pair.electrons:
                    self.assertAlmostEqual(
                        length(subtract(electron.position, pair.charge_center.position)),
                        expected_radius,
                    )

    def test_fixed_bond_lengths_do_not_drift_over_many_steps(self) -> None:
        target_lengths = {
            bond.bond_id: length(
                subtract(
                    self.atoms_by_id[bond.electrons[0].atom_id].position,
                    self.atoms_by_id[bond.electrons[1].atom_id].position,
                )
            )
            for bond in self.cluster.bonds
        }

        for _ in range(50):
            self.cluster.integrate(0.01)
            for bond in self.cluster.bonds:
                actual_length = length(
                    subtract(
                        self.atoms_by_id[bond.electrons[0].atom_id].position,
                        self.atoms_by_id[bond.electrons[1].atom_id].position,
                    )
                )
                self.assertAlmostEqual(actual_length, target_lengths[bond.bond_id], places=7)

    def test_render_electron_positions_do_not_change_physical_forces(self) -> None:
        before = self.cluster.force_model.calculate(self.cluster.particle_states).particle_forces
        for index, electron in enumerate(self.cluster.electrons):
            electron.position = (100.0 + index, -50.0, 25.0)

        after = self.cluster.force_model.calculate(self.cluster.particle_states).particle_forces

        self.assertEqual(after, before)

    def test_unpaired_electrons_remain_physical_particles(self) -> None:
        molecule = create_water_molecule(
            "free-electron-test",
            oxygen_free_electron_directions=((1.0, 0.0, 0.0),),
        )
        cluster = MoleculeCluster(molecule)

        free_states = [state for state in cluster.particle_states if state.particle_type.value == "electron"]

        self.assertEqual(len(free_states), 1)
        self.assertEqual(free_states[0].charge, -1.0)


if __name__ == "__main__":
    unittest.main()
