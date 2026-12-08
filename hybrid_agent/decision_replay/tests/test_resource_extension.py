"""Additional cards require explicit authorization and measured API capacity."""

from pathlib import Path
import tempfile
import unittest

from pyrualean_full.decision_replay.backend import capacity
from pyrualean_full.decision_replay.common import ReplayError, file_ref, write


class ResourceExtensionTests(unittest.TestCase):
    def setup_run(self, root, effective=16, passed=True, overlaps=2):
        write(root / "campaign.json", {"maximum_concurrent_A800_cards": 8})
        write(root / "authorization.json", {"run_root": str(root), "maximum_concurrent_A800_cards": 16})
        write(root / "proof.json", {"passed": passed, "actual_overlapping_requests": overlaps})
        write(
            root / "resource_capacity.json",
            {
                "authorization": file_ref(root / "authorization.json"),
                "effective_maximum_concurrent_A800_cards": effective,
                "api_concurrency_evidence": file_ref(root / "proof.json"),
            },
        )

    def test_default_cap_and_qualified_extension(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(capacity(root), 4)
            self.setup_run(root)
            self.assertEqual(capacity(root), 16)

    def test_unqualified_api_keeps_old_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.setup_run(root, effective=8, passed=False, overlaps=1)
            self.assertEqual(capacity(root), 8)

    def test_failed_or_serial_probe_cannot_enable_additional_cards(self):
        for passed, overlaps in [(False, 2), (True, 1)]:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                self.setup_run(root, passed=passed, overlaps=overlaps)
                with self.assertRaises(ReplayError):
                    capacity(root)

    def test_modified_authorization_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.setup_run(root)
            with (root / "authorization.json").open("a") as stream:
                stream.write(" ")
            with self.assertRaises(ReplayError):
                capacity(root)
