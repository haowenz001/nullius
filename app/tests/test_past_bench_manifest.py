"""A selection preserves episode state boundaries and rejects broken anchors."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import yaml

PATH = Path(__file__).resolve().parents[1] / 'nullius/catalogue/benchmarks/past-bench/manifest.py'
spec = importlib.util.spec_from_file_location('past_manifest_under_test', PATH)
manifest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manifest)


class Manifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.path = self.root / 'configs/self_evolve_v2/f_only.yaml'
        self.path.parent.mkdir(parents=True)
        self.entries = []
        for name, bucket, mode in [('learn', 'learn', 'continue'), ('near', 'evaluation', 'from_anchor'),
                                   ('far', 'evaluation', 'from_anchor'), ('control', 'control', 'fresh')]:
            task = self.root / 'tasks' / name / 'task.yaml'
            task.parent.mkdir(parents=True)
            task.write_text(yaml.safe_dump({'task_id': name, 'tools': []}))
            self.entries.append({'task': '../../tasks/' + name, 'family_id': 'F', 'label': name,
                'stage': name, 'bucket': bucket, 'history_mode': mode,
                'history_save_anchor': 'post_learn' if name == 'learn' else '',
                'history_load_anchor': 'post_learn' if mode == 'from_anchor' else '',
                'requires_fresh_session': name != 'learn'})

    def read(self):
        self.path.write_text(yaml.safe_dump({'episodes': self.entries}))
        return manifest.family_records(self.root)['F']['episodes']

    def test_near_and_far_restore_the_same_learned_anchor_in_published_order(self):
        rows = self.read()
        self.assertEqual([r['label'] for r in rows], ['learn', 'near', 'far', 'control'])
        self.assertEqual([r['load_anchor'] for r in rows[1:3]], ['post_learn', 'post_learn'])
        self.assertEqual(rows[-1]['history_mode'], 'fresh')
        self.assertTrue(rows[1]['fresh_session'])
        self.assertEqual((rows[0]['timeout_seconds'], rows[0]['max_turns']), (300, 20))

    def test_missing_anchor_and_duplicate_episode_are_refused(self):
        self.entries[0]['history_save_anchor'] = ''
        with self.assertRaisesRegex(ValueError, 'missing history anchor'):
            self.read()
        self.entries[0]['history_save_anchor'] = 'post_learn'
        self.entries[1]['label'] = 'learn'
        with self.assertRaisesRegex(ValueError, 'duplicate episode'):
            self.read()

    def test_a_task_outside_the_checkout_cannot_enter_the_selection(self):
        self.entries[0]['task'] = '../../..'
        with self.assertRaisesRegex(ValueError, 'leaves the pinned upstream'):
            self.read()

    def test_changing_fixture_content_changes_the_fingerprint(self):
        fixture = self.root / 'tasks/learn/fixture.json'
        fixture.write_text('{}')
        before = self.read()[0]['files_sha256']
        fixture.write_text('{"changed": true}')
        after = self.read()[0]['files_sha256']
        self.assertNotEqual(before, after)


if __name__ == '__main__':
    unittest.main()
