import tempfile
import unittest
from pathlib import Path

from evaluation_dashboard import classification_metrics
from evaluation_store import finish_run, load_runs, save_human_review, start_run


class EvaluationStoreTests(unittest.TestCase):
    def test_persists_aggregated_metrics_and_human_review(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "metrics.sqlite3"
            start_run("run-1", "2025-01-01T00:00:00+00:00", database_path)
            finish_run(
                "run-1",
                status="success",
                failure_stage=None,
                pathologist_attempted=True,
                pathologist_success=True,
                pathologist_latency_ms=125.0,
                pathologist_input_tokens=80,
                pathologist_output_tokens=45,
                extension_attempted=True,
                extension_success=True,
                extension_latency_ms=90.0,
                extension_input_tokens=110,
                extension_output_tokens=70,
                handoff_passed=True,
                guardrail_interventions=0,
                total_latency_ms=300.0,
                predicted_diagnosis="Leaf spot",
                database_path=database_path,
            )

            save_human_review(
                "run-1",
                reference_diagnosis="leaf-spot",
                advisory_helpful=True,
                advisory_grounded=False,
                database_path=database_path,
            )
            runs = load_runs(database_path=database_path)

        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["status"], "success")
        self.assertEqual(runs[0]["pathologist_input_tokens"], 80)
        self.assertEqual(runs[0]["reference_diagnosis"], "leaf-spot")
        self.assertEqual(runs[0]["advisory_helpful"], 1)
        self.assertEqual(runs[0]["advisory_grounded"], 0)
        self.assertNotIn("prompt", runs[0])
        self.assertNotIn("image", runs[0])


class ClassificationMetricTests(unittest.TestCase):
    def test_calculates_accuracy_and_macro_classification_scores(self) -> None:
        metrics = classification_metrics(
            [
                {
                    "predicted_diagnosis": "Leaf spot",
                    "reference_diagnosis": "leaf-spot",
                },
                {
                    "predicted_diagnosis": "Leaf spot",
                    "reference_diagnosis": "Blight",
                },
            ]
        )

        self.assertEqual(metrics["reviewed"], 2)
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["exact_match"], 0.5)
        self.assertAlmostEqual(metrics["precision"], 0.25)
        self.assertAlmostEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["f1"], 1 / 3)

    def test_does_not_claim_quality_scores_without_reference_labels(self) -> None:
        metrics = classification_metrics(
            [{"predicted_diagnosis": "Leaf spot", "reference_diagnosis": None}]
        )

        self.assertEqual(metrics["reviewed"], 0)
        self.assertEqual(metrics["accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
