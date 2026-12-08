import unittest
from Metrics.prompt_progress import PromptProgress


def contract(strict=True):
    return dict(stages=[dict(targets=['left']), dict(targets=['right'])],
                scores=[15, 100], strict_order=strict)


class ProgressTests(unittest.TestCase):
    def test_right_first_allowed_for_button_task(self):
        progress = PromptProgress(contract(False))
        rows = progress.update(0, [False, True])
        self.assertEqual(progress.score(False), 15)
        self.assertEqual(rows[0]['next_target_objects'], ['left'])
        progress.update(1, [True, True], final_ready=True)
        self.assertEqual(progress.score(True), 100)

    def test_button_final_score_requires_release_but_no_dwell(self):
        button = dict(task='set_button_colors',
                      stages=[dict(targets=['left']), dict(targets=['right'])],
                      scores=[15, 30], final_score=100, strict_order=False)
        progress = PromptProgress(button)
        progress.update(0, [True, False])
        self.assertEqual(progress.score(False), 15)
        progress.update(0.04, [True, True], final_ready=False)
        self.assertEqual(progress.score(False), 30)
        progress.update(0.08, [True, True], final_ready=True)
        self.assertEqual(progress.score(True), 100)

    def test_future_handling_irreversibly_freezes_score(self):
        progress = PromptProgress(contract())
        progress.update(0, [False, False])
        progress.update(1, [False, False], started=[1])
        progress.update(2, [True, False])
        progress.update(3, [True, True], final_ready=True)
        self.assertEqual(progress.score(True), 0)
        self.assertFalse(progress.reward_logged)

    def test_gripper_closure_does_not_create_loss(self):
        progress = PromptProgress(contract(False))
        progress.update(0, [True, False])
        rows = progress.update(1, [False, False], retained=[True, False])
        rows += progress.update(2, [False, False], retained=[True, False])
        self.assertFalse(any(row.get('event') == 'lost' for row in rows))

    def test_button_may_be_corrected_after_extra_press(self):
        progress = PromptProgress(contract(False))
        progress.update(0, [True, False])
        progress.update(1, [False, False])
        progress.update(2.1, [False, False])
        self.assertEqual(progress.targets(), {'left', 'right'})
        progress.update(3, [False, True])
        self.assertEqual(progress.score(False), 15)
        progress.update(4, [True, True], final_ready=True)
        self.assertEqual(progress.score(True), 100)

    def test_initial_uncover_state_is_not_violation(self):
        progress = PromptProgress(dict(stages=[{'targets': ['cup']}, {'targets': ['cup']}],
                                       scores=[5, 100], strict_order=True))
        progress.update(0, [False, True])
        progress.update(1, [True, False])
        progress.update(2, [False, True], final_ready=True)
        self.assertIsNone(progress.failed)
        self.assertEqual(progress.score(True), 100)


if __name__ == '__main__':
    unittest.main()
