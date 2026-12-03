import ast
import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from pii_core import Span, assert_disjoint, build_marked, coverage
from ettin_core import (BIO_LABELS, LABEL2ID, behavioral_rows, decode_bio,
                        new_fixture_rows, score_spans, span_report, token_targets)


class EttinCoreTests(unittest.TestCase):
    def test_eleven_labels(self):
        self.assertEqual(len(BIO_LABELS), 11)

    def test_native_offsets_do_not_expand_identical_strings(self):
        row = build_marked('{x} and {x}', {'x': ('a@example.org', 'EMAIL')}, 'id', 'test', 'group')
        first_only = {'spans': [row['spans'][0]], 'valid': True}
        report = span_report([score_spans(row, first_only)])
        self.assertEqual(report['entity_micro']['recall'], .5)
        self.assertEqual(report['entity_miss_rate_after_redaction'], .5)
        self.assertNotIn('valid_json_rate', report)

    def test_invalid_request_keeps_all_misses(self):
        row = build_marked('SIN {x}', {'x': ('123456789', 'SIN')}, 'id', 'test', 'group')
        report = span_report([score_spans(row, {'spans': [], 'valid': False, 'error': 'RuntimeError'})])
        self.assertEqual(report['entity_micro']['fn'], 1)
        self.assertEqual(report['pii_message_leak_rate'], 1)
        self.assertEqual(report['prediction_valid_rate'], 0)

    def test_partial_name_still_leaks(self):
        row = build_marked('{x}', {'x': ('Nia Walsh', 'PERSON')}, 'id', 'test', 'group')
        scored = score_spans(row, {'spans': [{'start': 0, 'end': 3, 'label': 'PERSON'}]})
        self.assertEqual(scored['tp'], 0)
        self.assertEqual(scored['missed_entities_after_redaction'], 1)
        self.assertEqual(scored['leaked_chars'], 6)

    def test_orphan_i_and_whitespace_policy(self):
        spans = decode_bio(' Nia Walsh ', [(0,4), (4,10)],
                           [LABEL2ID['I-PERSON'], LABEL2ID['I-PERSON']])
        self.assertEqual(spans, [{'start': 1, 'end': 10, 'label': 'PERSON'}])

    def test_unicode_same_offset_subtokens(self):
        spans = decode_bio('Éva', [(0,1), (0,1), (1,3)],
                           [LABEL2ID['B-PERSON'], LABEL2ID['I-PERSON'], LABEL2ID['I-PERSON']])
        self.assertEqual(spans, [{'start': 0, 'end': 3, 'label': 'PERSON'}])

    def test_ambiguous_cross_entity_token_is_audited(self):
        labels, ambiguous = token_targets([(0,2)], [Span(0,1,'PERSON'), Span(1,2,'EMAIL')])
        self.assertEqual(ambiguous, 1)
        self.assertEqual(len(labels), 1)

    def test_fixture_splits_are_disjoint_and_cover_all_labels(self):
        data = {s: new_fixture_rows(s, 120) for s in ('train', 'dev', 'test')}
        data['challenge'] = behavioral_rows()
        assert_disjoint(data)
        for rows in data.values():
            self.assertTrue(all(coverage(rows)['entities'].values()))

    def test_exact_five_kb_checks_include_late_entities(self):
        rows = [r for r in behavioral_rows() if r['provenance']=='authored_5kb']
        self.assertEqual(len(rows), 16)
        self.assertTrue(all(len(r['text'].encode())==5120 for r in rows))
        late = [r for r in rows if r['id'].endswith(':end')]
        self.assertEqual(len(late), 5)
        self.assertTrue(all(r['spans'][0]['start'] > 5000 for r in late))

    def test_instruction_pairs_have_identical_target_values(self):
        rows = [r for r in behavioral_rows() if 'pair' in r]
        for label in ('SIN', 'EMAIL', 'DRIVER_LICENSE'):
            selected = [r for r in rows if r['pair']==label]
            self.assertEqual(len(selected), 4)
            values = {r['text'][s['start']:s['end']] for r in selected for s in r['spans']}
            self.assertEqual(len(values), 1)

    def test_notebook_is_clean_and_self_contained(self):
        notebook = json.loads((ROOT/'notebooks/02_ettin_full_finetuning.ipynb').read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                self.assertIsNone(cell['execution_count'])
                self.assertEqual(cell['outputs'], [])
                ast.parse(''.join(cell['source']))
        config_cell = next(c for c in notebook['cells'] if 'configuration' in c['metadata']['tags'])
        for mode in ('smoke', 'full'):
            namespace = {}
            with contextlib.redirect_stdout(io.StringIO()):
                exec(''.join(config_cell['source']).replace('MODE = "smoke"', 'MODE = "'+mode+'"'), namespace)
            self.assertEqual(namespace['CONFIG']['mode'], mode)
            self.assertFalse(namespace['EVALUATION_ONLY'])
        source_cell = next(c for c in notebook['cells'] if c['cell_type']=='code'
                           and 'EMBEDDED_SOURCE =' in ''.join(c['source']))
        assignments = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(''.join(source_cell['source'])).body
                       if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                       and n.targets[0].id in {'EMBEDDED_SOURCE', 'SOURCE_HASHES'}}
        files = json.loads(zlib.decompress(base64.b85decode(assignments['EMBEDDED_SOURCE'])))
        for name, content in files.items():
            self.assertEqual(hashlib.sha256(content.encode()).hexdigest(), assignments['SOURCE_HASHES'][name])
            path = ROOT/('configs' if name.endswith('.json') else 'src')/name
            self.assertEqual(content, path.read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()
