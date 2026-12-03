import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock,patch
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from app_backend import BackendError
from app_presenter import InputError,present
from ettin_backend import EttinEngine,load_config,remote_settings,verify_directory
from ettin_policy import apply_policy as deployed_policy
from ettin_precision import apply_policy as calibrated_policy
from ettin_v2_fixtures import short_rows
from pii_core import build_marked
from test_pii_core import test_directory

spec=importlib.util.spec_from_file_location('ettin_publisher',ROOT/'scripts/publish_ettin_deployment.py')
publisher=importlib.util.module_from_spec(spec)
sys.path.insert(0,str(ROOT/'scripts'))
spec.loader.exec_module(publisher)


class EttinDeploymentTests(unittest.TestCase):
    def test_deployed_policy_matches_frozen_calibration_on_gold_and_fragments(self):
        for row in short_rows('dev',72):
            predictions=[{'spans':row['spans'],'valid':True},{'spans':[],'valid':True}]
            fragments=[{**p,'end':min(p['start']+2,p['end'])} if p['label']=='SIN' else p for p in row['spans']]
            predictions.append({'spans':fragments,'valid':True})
            for prediction in predictions:
                self.assertEqual(deployed_policy(row,prediction,'assemble_negative_context'),
                                 calibrated_policy(row,prediction,'assemble_negative_context'))

    def test_native_offsets_do_not_expand_repeated_strings(self):
        text='a@example.org and a@example.org'
        result=present(text,{'representation':'native_spans','valid':True,'needs_review':False,
            'spans':[{'start':0,'end':13,'label':'EMAIL'}],'raw':'{}'})
        self.assertEqual(len(result.entities),1)
        self.assertEqual(result.redacted_text,'█'*13+' and a@example.org')

    def test_unresolved_sin_shows_spans_but_withholds_redaction(self):
        text='Canadian SIN 1234.'
        result=present(text,{'representation':'native_spans','valid':True,'needs_review':True,
            'spans':[{'start':13,'end':17,'label':'SIN'}],'raw':'{}'})
        self.assertEqual(result.status,'needs_review')
        self.assertEqual(result.redacted_text,'')
        self.assertEqual(len(result.entities),1)
        self.assertTrue(result.details['review_required'])

    def test_empty_or_invalid_native_result_never_returns_original_as_redacted(self):
        for valid,spans,status in [(True,[],'no_entities_detected'),
                                  (False,[],'needs_review'),
                                  (True,[{'start':-1,'end':5,'label':'SIN'}],'needs_review')]:
            result=present('hello',{'representation':'native_spans','valid':valid,'spans':spans,'raw':'{}'})
            self.assertEqual(result.status,status)
            self.assertEqual(result.redacted_text,'')

    def test_oversize_input_is_rejected_before_model_load(self):
        engine=EttinEngine(environ={})
        with patch.object(engine,'_ready') as ready:
            with self.assertRaises(InputError):
                engine.predict('x'*5121)
            ready.assert_not_called()

    def test_model_identity_and_policy_are_pinned(self):
        config=load_config()
        self.assertEqual(config['selected_checkpoint_step'],800)
        self.assertEqual(config['policy']['policy'],'assemble_negative_context')
        self.assertEqual(config['policy']['implementation'],'ettin_policy.apply_policy')
        self.assertNotIn('training_args.bin',config['files'])
        self.assertEqual(len(config['files']),7)

    def test_private_model_requires_commit_and_token(self):
        for env in ({},{'PII_ETTIN_REPO_ID':'mldscz/model','PII_ETTIN_REVISION':'main','HF_TOKEN':'test'},
                    {'PII_ETTIN_REPO_ID':'mldscz/model','PII_ETTIN_REVISION':'a'*40}):
            with self.assertRaises(BackendError):
                remote_settings(env)
        self.assertEqual(remote_settings({'PII_ETTIN_REPO_ID':'mldscz/model','PII_ETTIN_REVISION':'a'*40,'HF_TOKEN':'test'}),
                         ('mldscz/model','a'*40))

    def test_artifact_mismatch_stops_before_loading(self):
        with test_directory() as directory:
            (directory/'model.safetensors').write_bytes(b'wrong')
            with self.assertRaises(BackendError):
                verify_directory(directory,{'files':{'model.safetensors':'0'*64},'policy':{}})

    def test_inference_exception_never_echoes_text_or_credentials(self):
        engine=EttinEngine(environ={})
        with patch.object(engine,'_ready',side_effect=BackendError('Not configured.')):
            with self.assertRaisesRegex(BackendError,'Not configured'):
                engine.predict('private@example.org')
        from deployment_app import analyze
        fake=SimpleNamespace(configured=True,predict=MagicMock(side_effect=RuntimeError('secret private@example.org')))
        result=analyze('private@example.org','ettin',{'ettin':fake})
        self.assertNotIn('private@example.org',str(result))
        self.assertEqual(result[-1]['status'],'error')

    def test_private_model_paths_are_blocked_by_app(self):
        from deployment_app import private_paths
        with test_directory() as directory:
            engine=EttinEngine(environ={'PII_ETTIN_LOCAL_DIR':str(directory),'HF_HOME':str(directory/'cache')})
            paths=private_paths({'ettin':engine})
            self.assertIn(str(directory.resolve()),paths)
            self.assertIn(str((directory/'cache').resolve()),paths)

    def test_unexpected_zip_members_are_rejected_without_extraction(self):
        with test_directory() as directory:
            bundle=directory/'bad.zip'
            with zipfile.ZipFile(bundle,'w') as z:
                z.writestr('../../escape.txt','bad')
            with patch.object(publisher,'ROOT',directory/'public-source'):
                with self.assertRaisesRegex(RuntimeError,'unexpected'):
                    publisher.unpack_bundle(bundle,directory/'private')
            self.assertFalse((directory/'escape.txt').exists())

    def test_staging_inside_public_source_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'outside the public'):
            publisher.unpack_bundle(ROOT/'missing.zip',ROOT/'private')

    def test_public_payload_has_native_app_and_no_weights(self):
        payload=publisher.source_payload()
        self.assertIn('src/ettin_policy.py',payload)
        self.assertIn('src/ettin_backend.py',payload)
        self.assertFalse(any(name.endswith(('.safetensors','.bin','.zip','.gguf')) for name in payload))

    def test_publisher_rejects_public_artifact_repo_before_upload(self):
        api=MagicMock()
        api.whoami.return_value={'name':'mldscz'}
        api.space_info.return_value=SimpleNamespace(sdk='gradio',sha='s')
        api.get_space_runtime.return_value=SimpleNamespace(requested_hardware='zero-a10g')
        api.model_info.return_value=SimpleNamespace(private=False,sha='m')
        with patch.object(publisher,'verify_directory',return_value=ROOT),patch.object(publisher,'ensure_project_repo'):
            with self.assertRaisesRegex(RuntimeError,'remain private'):
                publisher.publish(api,'mldscz/pii_detect_qwen_qlora','mldscz/qwen3-pii-v2-adapter',ROOT)
        api.create_commit.assert_not_called()
        api.add_space_variable.assert_not_called()

    def test_publisher_appends_private_prefix_without_changing_qwen_or_hardware(self):
        api=MagicMock()
        api.whoami.return_value={'name':'mldscz'}
        api.space_info.return_value=SimpleNamespace(sdk='gradio',sha='s')
        api.get_space_runtime.return_value=SimpleNamespace(requested_hardware='zero-a10g')
        api.model_info.return_value=SimpleNamespace(private=True,sha='m')
        with patch.object(publisher,'verify_directory',return_value=ROOT),patch.object(publisher,'ensure_project_repo'),\
             patch.object(publisher,'commit_files',side_effect=[SimpleNamespace(oid='a'*40),SimpleNamespace(oid='b'*40)]) as commit:
            result=publisher.publish(api,'mldscz/pii_detect_qwen_qlora','mldscz/qwen3-pii-v2-adapter',ROOT)
        self.assertTrue(all(name.startswith('ettin/') for name in commit.call_args_list[0].args[3]))
        self.assertEqual({c.kwargs['key'] for c in api.add_space_variable.call_args_list},
                         {'PII_ETTIN_REPO_ID','PII_ETTIN_REVISION'})
        api.request_space_hardware.assert_not_called()
        api.add_space_secret.assert_not_called()
        self.assertTrue(result['qwen_revision_unchanged'])

    def test_export_notebook_is_clean_cpu_only_and_excludes_training_records(self):
        notebook=json.loads((ROOT/'notebooks/05_export_ettin_deployment.ipynb').read_text(encoding='utf-8'))
        text=''
        for cell in notebook['cells']:
            if cell['cell_type']=='code':
                self.assertEqual(cell['outputs'],[])
                self.assertIsNone(cell['execution_count'])
                source=''.join(cell['source'])
                ast.parse(source)
                text+=source
        self.assertNotIn('training_args.bin',text)
        self.assertNotIn('prepared_data.json',text)
        self.assertNotIn('torch',text)
        self.assertNotIn('HF_TOKEN',text)


if __name__=='__main__':
    unittest.main()
