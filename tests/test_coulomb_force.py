import unittest

from dirabo.chem.coulomb_force import CoulombForceModel
from dirabo.chem.particles import ParticleState
from dirabo.chem.types import ParticleType


class CoulombForceTests(unittest.TestCase):
    def test_pair_charge_centers_repel_as_single_charges(self) -> None:
        particles = (
            ParticleState(
                "lp-1:charge",
                "A",
                (0.0, 0.0, 0.0),
                -2.0,
                ParticleType.LONE_PAIR,
                2.0,
                molecule_id=1,
                owner_atom_ids=("A",),
            ),
            ParticleState(
                "lp-2:charge",
                "B",
                (1.0, 0.0, 0.0),
                -2.0,
                ParticleType.LONE_PAIR,
                2.0,
                molecule_id=2,
                owner_atom_ids=("B",),
            ),
        )

        forces = CoulombForceModel().calculate(particles).particle_forces

        self.assertLess(forces["lp-1:charge"][0], 0.0)
        self.assertAlmostEqual(forces["lp-1:charge"][0], -forces["lp-2:charge"][0])

    def test_bond_axis_alignment_pushes_both_nuclei_toward_charge_axis(self) -> None:
        particles = (
            ParticleState(
                "A:nucleus",
                "A",
                (0.0, 0.0, 0.0),
                1.0,
                ParticleType.NUCLEUS,
                10.0,
                molecule_id=1,
                nuclear_radius=0.1,
            ),
            ParticleState(
                "B:nucleus",
                "B",
                (2.0, 0.0, 0.0),
                1.0,
                ParticleType.NUCLEUS,
                10.0,
                molecule_id=1,
                nuclear_radius=0.1,
            ),
            ParticleState(
                "AB:charge",
                "A",
                (1.0, 1.0, 0.0),
                -2.0,
                ParticleType.BOND,
                2.0,
                bond_id="AB",
                molecule_id=1,
                owner_atom_ids=("A", "B"),
                owner_nucleus_positions=((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
                owner_nuclear_radii=(0.1, 0.1),
            ),
        )

        forces = CoulombForceModel(strength=0.0, bond_axis_stiffness=2.0).calculate(particles)

        self.assertGreater(forces.nucleus_electron_forces["A"][1], 0.0)
        self.assertGreater(forces.nucleus_electron_forces["B"][1], 0.0)
        self.assertAlmostEqual(
            forces.nucleus_electron_forces["A"][1],
            forces.nucleus_electron_forces["B"][1],
        )

    def test_bond_interactions_average_both_orbit_projections(self) -> None:
        nuclei = (
            ParticleState(
                "A:nucleus",
                "A",
                (0.0, 0.0, 0.0),
                0.0,
                ParticleType.NUCLEUS,
                10.0,
                molecule_id=1,
                nuclear_radius=0.1,
            ),
            ParticleState(
                "B:nucleus",
                "B",
                (2.0, 0.0, 0.0),
                0.0,
                ParticleType.NUCLEUS,
                10.0,
                molecule_id=1,
                nuclear_radius=0.1,
            ),
            ParticleState(
                "C:nucleus",
                "C",
                (4.0, 0.5, 0.0),
                1.0,
                ParticleType.NUCLEUS,
                10.0,
                molecule_id=2,
                nuclear_radius=0.1,
                electron_radius=0.1,
            ),
        )
        bond_center = ParticleState(
            "AB:charge",
            "A",
            (1.0, 0.0, 0.0),
            -2.0,
            ParticleType.BOND,
            2.0,
            bond_id="AB",
            molecule_id=1,
            bond_minimum_length=0.1,
            owner_atom_ids=("A", "B"),
            owner_nucleus_positions=((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
            owner_nuclear_radii=(0.1, 0.1),
            interaction_positions=((1.0, 0.0, 0.0), (1.0, 1.0, 0.0)),
        )
        model = CoulombForceModel(strength=1.0, bond_axis_stiffness=0.0)

        first_force = model.calculate((*nuclei, bond_center)).nucleus_electron_forces["C"]
        bond_center.interaction_positions = ((1.0, 0.0, 0.0), (1.0, -1.0, 0.0))
        second_force = model.calculate((*nuclei, bond_center)).nucleus_electron_forces["C"]

        self.assertNotEqual(first_force, second_force)


if __name__ == "__main__":
    unittest.main()
