from __future__ import annotations

import csv
import unittest
from pathlib import Path

from evaluator.runner import extract_answer, extract_answer_token


RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


class AnswerExtractionTests(unittest.TestCase):
    def test_does_not_treat_choice_discussion_as_final_answer(self) -> None:
        text = (
            "Choice B: None, None, -0.2756\n"
            "Choice C: None, None, -0.2687\n"
            "B and C are very similar."
        )
        self.assertIsNone(extract_answer_token(text, "multiple_choice_abcd"))

    def test_still_accepts_explicit_final_answer_and_standalone_token(self) -> None:
        self.assertEqual(extract_answer("Final answer: B", "multiple_choice_abcd"), "B")
        self.assertEqual(extract_answer("Reasoning omitted.\n\nT", "true_false"), "T")

    def test_existing_no_tool_smoke_answers_still_extract(self) -> None:
        path = RESULTS_DIR / "irts_cleaned_smoke_deepseek_v4_flash_no_tools_20260505_014820.csv"
        if not path.exists():
            self.skipTest(f"Smoke result not available: {path}")

        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        self.assertGreater(len(rows), 0)
        for row in rows:
            self.assertEqual(
                extract_answer(row["parsed_response"], row["answer_format"]),
                row["agent_answer"],
            )

    def test_known_incomplete_tool_smoke_responses_no_longer_extract(self) -> None:
        path = RESULTS_DIR / "irts_cleaned_smoke_deepseek_v4_flash_with_tools_20260505_015411.csv"
        if not path.exists():
            self.skipTest(f"Smoke result not available: {path}")

        with path.open(encoding="utf-8", newline="") as handle:
            rows = {row["question_id"]: row for row in csv.DictReader(handle)}

        for question_id in ("1050", "1550"):
            self.assertIn(question_id, rows)
            self.assertIsNone(
                extract_answer_token(rows[question_id]["parsed_response"], rows[question_id]["answer_format"])
            )


if __name__ == "__main__":
    unittest.main()
