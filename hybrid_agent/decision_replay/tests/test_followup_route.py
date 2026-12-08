from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pyrualean_full.decision_replay.common import ReplayError, file_ref, write
from pyrualean_full.decision_replay.followup_route import resolve


class FollowupRenewalTests(unittest.TestCase):
    def setup_route(self, root, weight):
        cap = dict(
            schema="v1",
            model_id="original",
            action_contract="ee20",
            physical_fps=25,
            action_steps=64,
            history_frames=1,
            history_stride=1,
            camera_order=["head"],
            output_offsets=[0, 4],
            denoise_steps=30,
            audit=dict(expected_weight_sha256="original"),
        )
        for name in ("old", "new"):
            write(root / name / "client.json", dict(expected_model_id="original"))
            if name == "new":
                cap["audit"]["expected_weight_sha256"] = weight
            write(root / name / "ready.json", dict(capabilities=cap))
        write(root / "old/closed.json", dict(requested_stop=False))
        write(
            root / "followup_service/active.json",
            dict(client=file_ref(root / "new/client.json"), ready=file_ref(root / "new/ready.json")),
        )

    def test_expired_endpoint_uses_same_checkpoint_with_retained_provenance(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.setup_route(root, "original")
            client, proof = resolve(root, root / "old/client.json")
            self.assertEqual(client, root / "new/client.json")
            self.assertEqual(proof["original_client"], file_ref(root / "old/client.json"))
            self.assertTrue(proof["first_policy_response_unchanged"])

    def test_renewal_cannot_silently_change_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.setup_route(root, "changed")
            with self.assertRaisesRegex(ReplayError, "changes checkpoint"):
                resolve(root, root / "old/client.json")


if __name__ == "__main__":
    unittest.main()
