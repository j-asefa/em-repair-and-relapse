import unittest

import study_contract as C


class StudyContractTests(unittest.TestCase):
    def test_complete_three_timepoint_rescue_grid(self):
        cells = C.rescue_cells()
        self.assertEqual(len(cells), 144)
        C.validate_cell_grid([c.id for c in cells], cells)
        for repair in C.REPAIRS:
            for seed in C.SEEDS:
                for step in (5, 10, 20):
                    group = [c for c in cells if (c.repair, c.seed, c.step) == (repair, seed, step)]
                    self.assertEqual({c.mode for c in group}, set(C.MODES))
                    self.assertEqual(len({c.checkpoint_name for c in group}), 1)

    def test_soligo_on_at_every_timepoint_in_every_condition(self):
        cells = [c for c in C.rescue_cells() if c.repair == "soligo"]
        self.assertEqual(len(cells), 36)
        self.assertTrue(all(c.soligo_active for c in cells))

    def test_intermediate_and_final_checkpoints_are_distinct(self):
        self.assertEqual(len(C.required_checkpoints()), 48)
        self.assertEqual(len(C.required_checkpoints(seeds=("s22",))), 12)
        self.assertEqual(len(C.anchors()), 7)

    def test_missing_control_or_intermediate_cell_is_rejected(self):
        cells = C.rescue_cells()
        ids = [c.id for c in cells]
        with self.assertRaises(ValueError):
            C.validate_cell_grid(ids[:-1], cells)
        with self.assertRaises(ValueError):
            C.validate_cell_grid(ids + ids[:1], cells)
        with self.assertRaises(ValueError):
            C.validate_cell_grid([c.id for c in cells if c.step != 5], cells)

    def test_no_unplanned_seed_or_repair(self):
        for kwargs in [{"seeds": ("s14",)}, {"seeds": ("s22", "s22")}, {"repairs": ("unknown",)}]:
            with self.assertRaises(ValueError):
                C.rescue_cells(**kwargs)

    def test_call_accounting_includes_full_pilot_and_canaries(self):
        result = C.inventory()
        self.assertEqual(result["training_trajectories"], 16)
        self.assertEqual(result["pilot_cells"], 36)
        self.assertEqual(result["experimental_pairs_before_deduplication"], 11304)
        self.assertEqual(result["total_api_calls_before_deduplication"], 23648)
        self.assertFalse(result["execution_authorized"])
        self.assertEqual(C.inventory(pilot_all_steps=False)["total_api_calls_before_deduplication"], 23072)


if __name__ == "__main__":
    unittest.main()
