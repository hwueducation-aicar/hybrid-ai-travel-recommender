"""Unit tests for the hybrid travel recommendation engine."""

import sys
import unittest
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from engine import (
    build_five_day_itinerary,
    load_travel_datasets,
    run_hybrid_travel_engine,
)


class TestHybridTravelEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.datasets = load_travel_datasets(PROJECT_DIR / "data")

    def test_default_two_students_under_5000(self):
        all_df, passed_df, ctx = run_hybrid_travel_engine(
            datasets=self.datasets,
            people=2,
            budget_per_person=5000,
            use_student_weekday_promo=True,
            enable_couple_share=True,
        )
        self.assertFalse(all_df.empty)
        self.assertGreaterEqual(len(passed_df), 3)
        # All passed packages strictly obey the 5000 NTD/person ceiling
        self.assertTrue((passed_df["effective_total_per_person"] <= 5000).all())
        # High-speed rail + car rental must be rejected
        rejected = all_df[~all_df["within_budget"]]
        self.assertTrue((rejected["transport_id"] == "T004").any())

    def test_itinerary_totals_match_package_cost_exactly(self):
        _, passed_df, ctx = run_hybrid_travel_engine(
            datasets=self.datasets,
            people=2,
            budget_per_person=5000,
            use_student_weekday_promo=True,
            enable_couple_share=True,
        )
        best = passed_df.iloc[0]
        itinerary = build_five_day_itinerary(best, ctx, use_student_weekday_promo=True)
        self.assertEqual(len(itinerary), 5)
        self.assertEqual(
            int(itinerary["當日每人小計"].sum()),
            int(best["effective_total_per_person"]),
        )
        self.assertEqual(int(itinerary["交通費(人)"].sum()), int(best["transport_cost"]))
        self.assertEqual(int(itinerary["住宿費(人)"].sum()), int(best["stay_cost"]))
        self.assertEqual(int(itinerary["餐飲費(人)"].sum()), int(best["food_cost"]))
        self.assertEqual(int(itinerary["門票/渡輪(人)"].sum()), int(best["ticket_cost"]))

    def test_without_promos_exceeds_5000_budget(self):
        _, passed_df, _ = run_hybrid_travel_engine(
            datasets=self.datasets,
            people=2,
            budget_per_person=5000,
            use_student_weekday_promo=False,
            enable_couple_share=False,
        )
        # Without student/weekday promos and couple sharing, base prices exceed 5000 NTD
        self.assertTrue(passed_df.empty)


if __name__ == "__main__":
    unittest.main()
