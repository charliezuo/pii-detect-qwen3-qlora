"""CPU/ZeroGPU isolation, bounded pipe protocol and owned-worker cleanup."""
import json
from pathlib import Path
import queue
import sys
import unittest
from unittest.mock import MagicMock,patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from app_backend import BackendError
from app_presenter import InputError
from ettin_process import CpuWorkerEngine


class FakeProcess:
    def __init__(self,ready=True):
        self.lines=queue.Queue()
        self.lines.put(json.dumps({'ready':ready,'protocol':1})+'\n')
        self.returncode=None
        self.requests=0
        self.stdin=MagicMock()
        self.stdin.write.side_effect=self.write
        self.stdout=MagicMock()
        self.stdout.readline.side_effect=lambda limit:self.lines.get(timeout=2)

    def write(self,line):
        request=json.loads(line)
        self.requests+=1
        self.lines.put(json.dumps({'id':request['id'],'result':{
            'representation':'native_spans','backend':'CPU','valid':True,'spans':[]}})+'\n')

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode=0
        self.lines.put('')

    def wait(self,timeout=None):
        return self.returncode


class EttinProcessTests(unittest.TestCase):
    def engine(self):
        return CpuWorkerEngine(environ={'PII_ETTIN_REPO_ID':'example/private-model',
            'PII_ETTIN_REVISION':'a'*40,'HF_TOKEN':'synthetic-test-secret'})

    def test_persistent_cpu_child_receives_text_only_over_pipe(self):
        process=FakeProcess()
        with patch('ettin_process.subprocess.Popen',return_value=process) as start:
            engine=self.engine()
            try:
                self.assertTrue(engine.predict('Synthetic message')['valid'])
                self.assertTrue(engine.predict('Second message')['valid'])
                self.assertEqual(process.requests,2)
                start.assert_called_once()
                args,kwargs=start.call_args
                self.assertNotIn('Synthetic message',str(args))
                self.assertNotIn('Synthetic message',str(kwargs['env']))
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'],'')
                self.assertEqual(kwargs['env']['HIP_VISIBLE_DEVICES'],'')
            finally:
                engine.close()
            self.assertEqual(process.poll(),0)

    def test_oversized_request_never_starts_child(self):
        engine=self.engine()
        with patch('ettin_process.subprocess.Popen') as start:
            with self.assertRaises(InputError):
                engine.predict('x'*5121)
            start.assert_not_called()

    def test_unexpected_startup_protocol_closes_owned_process(self):
        process=FakeProcess(ready=False)
        with patch('ettin_process.subprocess.Popen',return_value=process):
            with self.assertRaises(BackendError):
                self.engine().predict('Synthetic example')
        self.assertEqual(process.poll(),0)

    def test_worker_timeout_closes_process_and_does_not_echo_request(self):
        engine=self.engine()
        process=FakeProcess()
        engine._process=process
        engine._messages=MagicMock()
        engine._messages.get.side_effect=queue.Empty
        with self.assertRaises(BackendError) as error:
            engine._reply()
        self.assertNotIn('secret',str(error.exception))
        self.assertEqual(process.poll(),0)


if __name__=='__main__':
    unittest.main()
