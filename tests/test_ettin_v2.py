import ast
import base64
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import zipfile
import zlib

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from pii_core import LABELS, assert_disjoint, build_marked
from ettin_core import score_spans
from ettin_v2_fixtures import (FORMATS,fixture_audit,long_rows,short_rows,sin_format,
                               sin_metrics,values_for)
import ettin_v2_runtime as runtime
from test_pii_core import test_directory


class EttinV2Tests(unittest.TestCase):
    def test_each_sin_template_covers_every_format(self):
        for split,count in [('train',180),('dev',72),('test',72),('final',72)]:
            audit=fixture_audit(short_rows(split,count))
            self.assertEqual(set(audit['sin_formats']),set(FORMATS))
            self.assertEqual(len(set(audit['sin_formats'].values())),1)
            self.assertTrue(all(set(v)==set(FORMATS) for v in audit['sin_formats_by_template_family'].values()))

    def test_full_training_diversity(self):
        audit=fixture_audit(short_rows('train',1800)+long_rows('train',216))
        self.assertGreaterEqual(audit['distinct_person_names'],300)
        self.assertEqual(len(audit['email_domains']),5)
        self.assertEqual(set(audit['address_layouts']),{'0','1','2','3'})
        self.assertEqual(set(audit['sin_checksum']),{'valid','invalid'})

    def test_negative_order_numbers_use_all_formats(self):
        observed,leading_digits=set(),set()
        for i in range(180):
            for fmt in FORMATS:
                values,_=values_for('train',i,fmt)
                observed.add(sin_format(values['order'][0]))
                leading_digits.add(values['order'][0][0])
                self.assertIsNone(values['order'][1])
                self.assertEqual(sin_format(values['order'][0]),fmt)
        self.assertEqual(observed,set(FORMATS))
        self.assertGreaterEqual(len(leading_digits),8)

    def test_fixture_splits_have_disjoint_text_groups_and_person_values(self):
        data={s:short_rows(s,180 if s=='train' else 72)+long_rows(s,54)
              for s in ('train','dev','test','final')}
        assert_disjoint(data)
        people={s:{r['text'][p['start']:p['end']] for r in rows for p in r['spans'] if p['label']=='PERSON'}
                for s,rows in data.items()}
        for a in people:
            for b in people:
                if a!=b:
                    self.assertFalse(people[a]&people[b])

    def test_long_fixture_coverage(self):
        rows=long_rows('train',216)
        self.assertTrue(all(4096 <= len(r['text'].encode()) <= 5120 for r in rows))
        for label in LABELS:
            selected=[r for r in rows if any(p['label']==label for p in r['spans'])]
            self.assertEqual({r['position'] for r in selected},{'start','middle','end'})
        for position in ('start','middle','end'):
            self.assertEqual({sin_format(r['text'][p['start']:p['end']]) for r in rows
                if r['position']==position for p in r['spans'] if p['label']=='SIN'},set(FORMATS))
        self.assertTrue(any(not r['spans'] for r in rows))

    def test_sin_format_metrics_include_partial_and_negative_predictions(self):
        a=build_marked('Canadian SIN {x}.',{'x':('123 456 789','SIN')},'a','test','a')
        b=build_marked('Order {x}.',{'x':('654321987',None)},'b','test','b')
        pa={'spans':[{'start':a['spans'][0]['start'],'end':a['spans'][0]['start']+3,'label':'SIN'}]}
        start=b['text'].index('654321987')
        pb={'spans':[{'start':start,'end':start+9,'label':'SIN'}]}
        metrics=sin_metrics([a,b],[score_spans(a,pa),score_spans(b,pb)])
        self.assertEqual(metrics['spaces']['fn'],1)
        self.assertEqual(metrics['other']['fp'],1)
        self.assertEqual(metrics['compact']['false_positives_on_sin_free_messages'],1)

    def test_macro_f1_gives_sin_equal_weight(self):
        row=build_marked('{a} {b}',{'a':('a@example.org','EMAIL'),'b':('123456789','SIN')},'id','dev','id')
        result=runtime.report_for([row],[score_spans(row,{'spans':[row['spans'][0]]})])
        self.assertEqual(result['entity_macro_f1'],.5)

    def test_final_gate_disabled_never_touches_data(self):
        self.assertIn('reserved',runtime.evaluate_final(None,None,None,None,None,False)['status'])

    def test_final_gate_rejects_smoke_before_inference(self):
        with self.assertRaises(RuntimeError):
            runtime.evaluate_final(None,None,None,{'mode':'smoke'},None,True)

    def test_final_gate_rejects_changed_model(self):
        with test_directory() as d:
            root=Path(d)
            (root/'manifest.json').write_text('{}')
            (root/'final_evaluation_started.json').write_text('{}')
            with patch.object(runtime,'model_digest',return_value={'model':'new'}):
                with self.assertRaisesRegex(RuntimeError,'different model'):
                    runtime.evaluate_final(None,None,{'final':[]},{'mode':'full'},root,True)

    def test_replay_rejects_hash_mismatch(self):
        cfg={'hf_train':0,'hf_dev':0,'hf_test':0,'seed':77001,
             'synthetic_train':0,'synthetic_dev':0,'synthetic_test':0}
        with self.assertRaisesRegex(RuntimeError,'Historical replay hash mismatch'):
            runtime.replay_v1([],{'config':cfg,'run_name':'bad','prepared_data_sha256':'wrong'})

    def test_export_excludes_private_data(self):
        with test_directory() as d:
            root=Path(d)
            for name in ('manifest.json','data_audit.json','holdout_manifest.json','final_status.json',
                         'training_complete.json','gpu_report.json','gpu_per_entity.csv',
                         'regex_report.json','regex_per_entity.csv','selected_dev_report.json'):
                (root/name).write_text('{}')
            (root/'prepared_data.json').write_text('private')
            with contextlib.redirect_stdout(io.StringIO()):
                runtime.export_summary(root,root/'out.zip')
            with zipfile.ZipFile(root/'out.zip') as z:
                self.assertNotIn('prepared_data.json',z.namelist())
                self.assertNotIn('final_report.json',z.namelist())

    def test_clean_standalone_notebook_and_safe_defaults(self):
        notebook=json.loads((ROOT/'notebooks/03_ettin_v2_finetuning.ipynb').read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                self.assertEqual(cell['outputs'],[])
                self.assertIsNone(cell['execution_count'])
                ast.parse(''.join(cell['source']))
        configuration=next(''.join(c['source']) for c in notebook['cells'] if 'configuration' in c['metadata']['tags'])
        final_configs=[]
        for mode in ('smoke','full'):
            namespace={}
            with contextlib.redirect_stdout(io.StringIO()):
                exec(configuration.replace('MODE = "smoke"',f'MODE = "{mode}"'),namespace)
            self.assertFalse(namespace['RUN_FINAL_EVALUATION'])
            self.assertFalse(namespace['EVALUATION_ONLY'])
            config=namespace['CONFIG']
            final_configs.append({k:v for k,v in config.items() if k.endswith('_final') or k=='final_seed'})
            self.assertGreater(config['long_train'],0)
        self.assertEqual(*final_configs)
        source=next(''.join(c['source']) for c in notebook['cells'] if 'EMBEDDED_SOURCE =' in ''.join(c['source']))
        assignments={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(source).body
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
            and n.targets[0].id in ('EMBEDDED_SOURCE','SOURCE_HASHES')}
        files=json.loads(zlib.decompress(base64.b85decode(assignments['EMBEDDED_SOURCE'])))
        self.assertEqual(set(files),set(assignments['SOURCE_HASHES']))
        for name,content in files.items():
            self.assertEqual(hashlib.sha256(content.encode()).hexdigest(),assignments['SOURCE_HASHES'][name])
            directory='configs' if name.endswith('.json') else 'src'
            self.assertEqual(content,(ROOT/directory/name).read_text(encoding='utf-8'))


if __name__=='__main__':
    unittest.main()
