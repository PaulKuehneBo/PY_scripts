import unittest

from dirabo.chem.math import length, subtract
from dirabo.chem.molecule_cluster import MoleculeCluster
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
                self.assertAlmostEqual(
                    length(subtract(electron.position, pair.charge_center.position)),
                    electron.display_radius,
                )

    def test_orbit_constraints_hold_after_integration(self) -> None:
        self.cluster.integrate(0.01)

        for pair in self.cluster.lone_pairs:
            owner = self.atoms_by_id[pair.electrons[0].atom_id]
            self.assertAlmostEqual(
                length(subtract(pair.charge_center.position, owner.position)),
                owner.electron_radius,
            )
        for bond in self.cluster.bonds:
            for electron in bond.electrons:
                owner = self.atoms_by_id[electron.atom_id]
                self.assertAlmostEqual(
                    length(subtract(electron.position, owner.position)),
                    owner.electron_radius,
                )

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
