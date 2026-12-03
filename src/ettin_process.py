"""Keep CPU Transformers activity outside the ZeroGPU web/parent process."""
import atexit
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading

from app_backend import BackendError
from app_presenter import validate_input
from ettin_backend import EttinEngine


class CpuWorkerEngine:
    model_name=EttinEngine.model_name
    runtime_description=EttinEngine.runtime_description+' Runs in a separate CPU worker.'
    evidence_notice=EttinEngine.evidence_notice

    def __init__(self,environ=None):
        self._settings=EttinEngine(environ=environ)
        self._process=None
        self._messages=None
        self._lock=threading.RLock()
        self._sequence=0
        atexit.register(self.close)

    @property
    def configured(self):
        return self._settings.configured

    @property
    def private_paths(self):
        return self._settings.private_paths

    def _reply(self):
        try:
            line=self._messages.get(timeout=180)
            if line is None:
                raise ValueError('Worker exited')
            response=json.loads(line)
            if not isinstance(response,dict):
                raise ValueError('Invalid worker response')
            return response
        except (queue.Empty,ValueError,TypeError):
            self.close()
            raise BackendError('The CPU worker could not complete this request. No redacted result is provided.') from None

    def _start(self):
        if self._process is not None and self._process.poll() is None:
            return
        self.close()
        env=dict(self._settings.env)
        env.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',
                   HF_HUB_DISABLE_TELEMETRY='1',GRADIO_ANALYTICS_ENABLED='False')
        self._messages=queue.Queue(maxsize=2)
        try:
            self._process=subprocess.Popen([sys.executable,'-u','-B',str(Path(__file__).with_name('ettin_worker.py'))],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                text=True,encoding='utf-8',bufsize=1,env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        except OSError:
            self.close()
            raise BackendError('The CPU worker could not start.') from None
        process,messages=self._process,self._messages
        def read_output():
            try:
                while True:
                    line=process.stdout.readline(2*1024*1024)
                    if not line or not line.endswith('\n'):
                        break
                    messages.put(line)
            except (OSError,ValueError):
                pass
            finally:
                try:
                    messages.put_nowait(None)
                except queue.Full:
                    pass
        threading.Thread(target=read_output,daemon=True,name='ettin-cpu-pipe').start()
        if self._reply()!= {'ready':True,'protocol':1}:
            self.close()
            raise BackendError('The CPU worker could not initialize.')

    def predict(self,text):
        validate_input(text)
        if not self.configured:
            raise BackendError('Live Ettin inference is not configured.')
        with self._lock:
            self._start()
            self._sequence+=1
            try:
                self._process.stdin.write(json.dumps({'id':self._sequence,'text':text},ensure_ascii=True)+'\n')
                self._process.stdin.flush()
            except (OSError,ValueError):
                self.close()
                raise BackendError('The CPU worker could not receive this request.') from None
            response=self._reply()
            if response.get('id')!=self._sequence:
                self.close()
                raise BackendError('The CPU worker returned an invalid response.')
            if response.get('error'):
                raise BackendError('The CPU detector could not complete this request. No redacted result is provided.')
            result=response.get('result')
            if not isinstance(result,dict) or result.get('representation')!='native_spans' or result.get('backend')!='CPU':
                self.close()
                raise BackendError('The CPU worker returned an invalid result.')
            return result

    def close(self):
        with self._lock:
            process,self._process=self._process,None
            if process is not None:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
                for stream in (process.stdin,process.stdout):
                    if stream is not None:
                        stream.close()

