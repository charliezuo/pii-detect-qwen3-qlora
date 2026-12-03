import ast
import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
import zipfile
import zlib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pii_core import build_marked,digest
from ettin_precision import apply_policy,assess,calibrate,error_audit,guards
from ettin_precision_runtime import cached_source,targeted_rows,export_summary,training_data
from test_pii_core import test_directory


def row(text,values=None,key='example',source='synthetic_canadian_v2'):
    result=build_marked(text,values or {},key,'dev',key,source)
    return result


def prediction(r,spans=None):
    return {'id':r['id'],'spans':r['spans'] if spans is None else spans,'valid':True}


class PrecisionTests(unittest.TestCase):
    def test_complete_fragment_adds_missing_sin_characters(self):
        r=row('Canadian SIN: {x}.',{'x':('123 456 789','SIN')})
        span=r['spans'][0]
        parts=[{**span,'end':span['start']+3},{**span,'start':span['start']+4}]
        p=apply_policy(r,prediction(r,parts),'assemble')
        self.assertEqual(p['spans'],r['spans'])
        self.assertFalse(p['needs_review'])

    def test_negative_reference_suppression_is_scoped_to_its_value(self):
        r=row('Order 123456789; Canadian SIN {x}.',{'x':('987654321','SIN')})
        start=r['text'].index('123456789')
        p=prediction(r,[{'start':start,'end':start+9,'label':'SIN'}]+r['spans'])
        self.assertEqual(apply_policy(r,p,'negative_context')['spans'],r['spans'])

    def test_assembly_cannot_overlap_a_retained_sin_span(self):
        r=row('Canadian SIN 123456789 extra.')
        start=r['text'].index('123456789')
        spans=[{'start':start,'end':start+3,'label':'SIN'},
               {'start':start+4,'end':start+12,'label':'SIN'}]
        result=apply_policy(r,prediction(r,spans),'assemble')
        self.assertEqual(result['spans'],spans)
        self.assertTrue(result['needs_review'])

    def test_us_ssn_and_uk_ni_are_explicit_negatives(self):
        for text,value in [('US SSN 123-45-6789.','123-45-6789'),
                           ('UK NI QQ 12 34 56 C.','12 34 56')]:
            r=row(text)
            start=text.index(value)
            p=prediction(r,[{'start':start,'end':start+len(value),'label':'SIN'}])
            self.assertEqual(apply_policy(r,p,'negative_context')['spans'],[])

    def test_competing_positive_sin_context_prevents_suppression(self):
        r=row('Order {x} is my Canadian SIN.',{'x':('123456789','SIN')})
        self.assertEqual(apply_policy(r,prediction(r),'negative_context')['spans'],r['spans'])

    def test_invalid_checksum_stated_sin_is_retained(self):
        r=row('Canadian SIN {x} has a possible typo.',{'x':('900000002','SIN')})
        self.assertEqual(apply_policy(r,prediction(r),'assemble_negative_context')['spans'],r['spans'])

    def test_malformed_sin_is_retained_for_review(self):
        r=row('Canadian SIN 1234 is written here.')
        start=r['text'].index('1234')
        p=prediction(r,[{'start':start,'end':start+4,'label':'SIN'}])
        result=apply_policy(r,p,'assemble_negative_context')
        self.assertEqual(result['spans'],p['spans'])
        self.assertTrue(result['needs_review'])

    def test_no_regex_only_detections(self):
        r=row('Canadian SIN {x}.',{'x':('123456789','SIN')})
        self.assertEqual(apply_policy(r,prediction(r,[]),'assemble')['spans'],[])

    def test_other_pii_label_is_not_removed(self):
        r=row('Passport note; driver licence {x}.',{'x':('D7654321','DRIVER_LICENSE')})
        self.assertEqual(apply_policy(r,prediction(r),'negative_context')['spans'],r['spans'])

    def test_policy_calibration_uses_guarded_precision_and_assembly(self):
        a=row('Canadian SIN {x}.',{'x':('123 456 789','SIN')},'positive')
        span=a['spans'][0]
        p1=prediction(a,[{**span,'end':span['start']+3},{**span,'start':span['start']+4}])
        b=row('Invoice 987654321.','' or {},'negative')
        start=b['text'].index('987654321')
        p2=prediction(b,[{'start':start,'end':start+9,'label':'SIN'}])
        result=calibrate([a,b],[p1,p2])
        self.assertEqual(result['selected_policy'],'assemble_negative_context')
        trial=result['trials'][result['selected_policy']]
        self.assertTrue(trial['guard']['passed'])
        self.assertEqual(trial['report']['entity_micro']['precision'],1)
        self.assertEqual(trial['report']['entity_micro']['recall'],1)
        self.assertEqual(trial['report']['pii_message_leak_rate'],0)

    def test_leakage_guard_blocks_a_fake_precision_improvement(self):
        r=row('Canadian SIN {x}.',{'x':('123456789','SIN')})
        baseline,bs,_=assess([r],[prediction(r)])
        candidate,cs,_=assess([r],[prediction(r,[])])
        result=guards(baseline,candidate,True,bs,cs)
        self.assertFalse(result['passed'])
        self.assertIn('per_message:leak_increase',result['reasons'])

    def test_failed_and_invalid_predictions_keep_review_and_misses(self):
        r=row('Canadian SIN {x}.',{'x':('123456789','SIN')})
        for p in ({'id':r['id'],'valid':False},
                  {'id':r['id'],'valid':True,'spans':[{'start':-1,'end':99,'label':'SIN'}]}):
            report,_,processed=assess([r],[p])
            self.assertEqual(report['entity_micro']['fn'],1)
            self.assertEqual(report['pii_message_leak_rate'],1)
            self.assertTrue(processed[0]['needs_review'])

    def test_error_audit_has_no_raw_values(self):
        r=row('Invoice 987654321.')
        start=r['text'].index('987654321')
        p=prediction(r,[{'start':start,'end':start+9,'label':'SIN'}])
        result=error_audit([r],[p])
        self.assertNotIn('987654321',json.dumps(result))
        self.assertEqual(result['false_sin_overlap_categories']['outside_gold_pii'],1)

    def test_cached_predictions_must_match_ids_and_report(self):
        r=row('Canadian SIN {x}.',{'x':('123456789','SIN')})
        report,_,_=assess([r],[prediction(r)])
        with test_directory() as directory:
            (directory/'private_results').mkdir()
            path=directory/'private_results/selected_dev_predictions.jsonl'
            path.write_text(json.dumps(prediction(r))+'\n')
            self.assertEqual(len(cached_source(directory,[r],'selected_dev',report)),1)
            bad={**prediction(r),'id':'wrong'}
            path.write_text(json.dumps(bad)+'\n')
            with self.assertRaises(RuntimeError):
                cached_source(directory,[r],'selected_dev',report)

    def test_new_training_values_cannot_overlap_protected_data(self):
        rows=targeted_rows(96,[])
        self.assertTrue(any(not r['spans'] for r in rows))
        with self.assertRaises(RuntimeError):
            targeted_rows(96,[rows[0]])

    def test_continuation_data_is_frozen_before_resume(self):
        rows=targeted_rows(96,[])
        data={s:[] for s in ('dev','test','final','challenge')}
        with test_directory() as directory:
            cache=directory/'private_training_data.json'
            cache.write_text(json.dumps(rows),encoding='utf-8')
            (directory/'training_data_audit.json').write_text(json.dumps({
                'data_sha256':digest(json.dumps(rows,sort_keys=True,ensure_ascii=False))}))
            self.assertEqual(training_data(data,{},None,None,directory),rows)
            cache.write_text('[]')
            with self.assertRaisesRegex(RuntimeError,'Frozen continuation'):
                training_data(data,{},None,None,directory)

    def test_summary_excludes_private_errors_and_training_messages(self):
        names=['manifest.json','final_status.json','baseline_dev_report.json','baseline_engine.json',
               'development_sin_error_audit.json','baseline_calibration.json','selected_candidate.json',
               'decoder_policy.json','selection_report.json']
        with test_directory() as directory:
            for name in names:
                (directory/name).write_text('{}')
            (directory/'private_training_data.json').write_text('private')
            export_summary(directory,directory/'out.zip')
            with zipfile.ZipFile(directory/'out.zip') as z:
                self.assertEqual(set(z.namelist()),set(names))

    def test_clean_notebook_has_no_final_prediction_stage(self):
        notebook=json.loads((ROOT/'notebooks/04_ettin_canadian_precision.ipynb').read_text(encoding='utf-8'))
        code_cells=[c for c in notebook['cells'] if c['cell_type']=='code']
        for cell in code_cells:
            self.assertEqual(cell['outputs'],[])
            self.assertIsNone(cell['execution_count'])
            ast.parse(''.join(cell['source']))
        cfg=next(''.join(c['source']) for c in code_cells if 'configuration' in c['metadata']['tags'])
        for mode in ('calibrate','smoke','full'):
            ns={}
            with contextlib.redirect_stdout(io.StringIO()):
                exec(cfg.replace('MODE = "calibrate"',f'MODE = "{mode}"'),ns)
            self.assertEqual(ns['CONFIG']['mode'],mode)
        plain=[c for c in code_cells if 'EMBEDDED_SOURCE=' not in ''.join(c['source'])]
        self.assertFalse(any('evaluate_final(' in ''.join(c['source']) for c in plain))
        source=next(''.join(c['source']) for c in code_cells if 'EMBEDDED_SOURCE=' in ''.join(c['source']))
        assignments={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(source).body
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
            and n.targets[0].id in ('EMBEDDED_SOURCE','SOURCE_HASHES')}
        files=json.loads(zlib.decompress(base64.b85decode(assignments['EMBEDDED_SOURCE'])))
        for name,content in files.items():
            self.assertEqual(hashlib.sha256(content.encode()).hexdigest(),assignments['SOURCE_HASHES'][name])
            path=ROOT/('configs' if name.endswith('.json') else 'src')/name
            self.assertEqual(content,path.read_text(encoding='utf-8'))


if __name__=='__main__':
    unittest.main()
