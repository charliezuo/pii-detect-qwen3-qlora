"""Verified CPU Ettin inference with the approved SIN policy and native offsets."""
from __future__ import annotations
import json
import os
from pathlib import Path
import re
import threading
import time

from app_backend import BackendError,PROJECT,checked_file,sha256_file
from app_presenter import validate_input
from ettin_core import BIO_LABELS,ID2LABEL,LABEL2ID,decode_bio,encode_windows
from ettin_policy import POLICY_SOURCE_SHA256,apply_policy


def load_config():
    config=json.loads((PROJECT/'configs/ettin_deployment.json').read_text(encoding='utf-8'))
    if (sha256_file(Path(__file__).with_name('ettin_policy.py'))!=config['policy_implementation_sha256']
            or POLICY_SOURCE_SHA256!=config['calibration_policy_source_sha256']
            or config['policy']['policy']!='assemble_negative_context'):
        raise BackendError('The deployed SIN policy does not match the approved calibration.')
    return config


def verify_directory(directory,config):
    directory=Path(directory).resolve()
    for name,expected in config['files'].items():
        if Path(name).name!=name:
            raise BackendError('Invalid model artifact name.')
        checked_file(directory/name,expected)
    if json.loads((directory/'decoder_policy.json').read_text(encoding='utf-8'))!=config['policy']:
        raise BackendError('The model bundle contains a different SIN policy.')
    return directory


def remote_settings(env):
    repo=env.get('PII_ETTIN_REPO_ID','')
    revision=env.get('PII_ETTIN_REVISION','')
    if not re.fullmatch(r'[\w.-]+/[\w.-]+',repo) or not re.fullmatch(r'[a-f0-9]{40}',revision):
        raise BackendError('The private Ettin model and immutable revision are not configured.')
    if not env.get('HF_TOKEN'):
        raise BackendError('Private model access is not configured.')
    return repo,revision


def fetch_model(config,env):
    """Immutable URL + per-file SHA; no HEAD dependency or credential logging."""
    import httpx
    from huggingface_hub import hf_hub_url
    repo,revision=remote_settings(env)
    cache=Path(env.get('HF_HOME',str(Path.home()/'.cache/huggingface')))
    directory=cache/'pii-verified-ettin'/revision
    directory.mkdir(parents=True,exist_ok=True)
    with httpx.Client(follow_redirects=True,timeout=90) as client:
        for name,sha in config['files'].items():
            target=directory/name
            if target.is_file() and sha256_file(target)==sha:
                continue
            temporary=directory/(name+'.partial')
            limit=300*1024*1024 if name=='model.safetensors' else 10*1024*1024
            try:
                url=hf_hub_url(repo,config['private_repo_prefix']+name,revision=revision)
                with client.stream('GET',url,headers={'Authorization':'Bearer '+env['HF_TOKEN']}) as response:
                    response.raise_for_status()
                    total=0
                    with temporary.open('wb') as f:
                        for block in response.iter_bytes(1024*1024):
                            total+=len(block)
                            if total>limit:
                                raise BackendError('Model artifact size limit exceeded.')
                            f.write(block)
                checked_file(temporary,sha)
                temporary.replace(target)
            except Exception:
                temporary.unlink(missing_ok=True)
                raise BackendError('Ettin model download or verification failed. Contact the app owner.') from None
    return verify_directory(directory,config)


class CompleteWindowTokenizer:
    """Keep the frozen alignment checker; construct overflow before postprocessing.

    Tokenizers 0.23.1 can replace existing overflow when its special-token
    postprocessor truncates again. Encoding.truncate followed by post_process
    with truncation disabled preserves all windows and the original offsets.
    """
    def __init__(self,tokenizer):
        self.tokenizer=tokenizer

    def __getattr__(self,name):
        return getattr(self.tokenizer,name)

    def __call__(self,text,**kwargs):
        if not kwargs.get('return_overflowing_tokens'):
            return self.tokenizer(text,**kwargs)
        backend=self.tokenizer.backend_tokenizer
        backend.no_truncation()
        backend.no_padding()
        encoding=backend.encode(text,add_special_tokens=False)
        capacity=kwargs['max_length']-self.tokenizer.num_special_tokens_to_add(False)
        encoding.truncate(capacity,stride=kwargs['stride'],direction='right')
        processed=backend.post_process(encoding,add_special_tokens=True)
        windows=[processed]+processed.overflowing
        return {'input_ids':[e.ids for e in windows],
                'attention_mask':[e.attention_mask for e in windows],
                'offset_mapping':[e.offsets for e in windows],
                'special_tokens_mask':[e.special_tokens_mask for e in windows]}


def native_predict(model,tokenizer,text,config):
    """FP32 CPU only; every accepted token is covered by overlapping windows."""
    import torch
    if next(model.parameters()).device.type!='cpu':
        raise BackendError('Ettin must use the configured CPU backend.')
    features,offsets,_,_=encode_windows(CompleteWindowTokenizer(tokenizer),{'text':text,'spans':[]},config['max_length'],config['stride'])
    sums=torch.zeros(len(offsets),len(BIO_LABELS),dtype=torch.float32)
    counts=torch.zeros(len(offsets),1,dtype=torch.float32)
    with torch.inference_mode():
        for start in range(0,len(features),config['inference_batch_size']):
            batch=features[start:start+config['inference_batch_size']]
            inputs=tokenizer.pad([{k:f[k] for k in ('input_ids','attention_mask')} for f in batch],return_tensors='pt')
            logits=model(**inputs).logits.float()
            for j,feature in enumerate(batch):
                local=[i for i,p in enumerate(feature['positions']) if p is not None]
                positions=[feature['positions'][i] for i in local]
                sums[positions]+=logits[j,local]
                counts[positions]+=1
            del inputs,logits
    if not bool(torch.isfinite(sums).all()) or bool((counts==0).any()):
        raise BackendError('The detector returned an incomplete numeric result.')
    spans=decode_bio(text,offsets,(sums/counts).argmax(-1).tolist())
    return {'spans':spans,'valid':True,'input_tokens':len(offsets),'chunks':len(features)}


class EttinEngine:
    model_name='Ettin-68M + SIN policy'
    runtime_description='Ettin-68M run_2, native token classification, FP32 on CPU, approved SIN policy.'
    evidence_notice='The recorded results use cached Colab GPU predictions plus the SIN policy. Full deployment CPU accuracy and hosted latency require separate verification. The final holdout remains reserved.'
    def __init__(self,config=None,environ=None):
        self.config=config or load_config()
        self.env=dict(os.environ if environ is None else environ)
        self._model=None
        self._directory=None
        self._lock=threading.Lock()

    @property
    def configured(self):
        local=self.env.get('PII_ETTIN_LOCAL_DIR')
        if local:
            return Path(local).is_dir()
        try:
            remote_settings(self.env)
            return True
        except BackendError:
            return False

    @property
    def private_paths(self):
        paths=[str(Path(self.env.get('HF_HOME',str(Path.home()/'.cache/huggingface'))).resolve())]
        if self.env.get('PII_ETTIN_LOCAL_DIR'):
            paths.append(str(Path(self.env['PII_ETTIN_LOCAL_DIR']).resolve()))
        return paths

    def _ready(self):
        if self._model is not None:
            return
        if not self.configured:
            raise BackendError('Live Ettin inference is not configured.')
        try:
            directory=verify_directory(self.env['PII_ETTIN_LOCAL_DIR'],self.config) if self.env.get('PII_ETTIN_LOCAL_DIR') else fetch_model(self.config,self.env)
            import torch
            from transformers import AutoConfig,AutoModelForTokenClassification
            torch.set_num_threads(self.config['threads'])
            model_config=AutoConfig.from_pretrained(directory,local_files_only=True,trust_remote_code=False)
            # Transformers 4.x uses this config field; 5.x removed the constructor
            # kwarg. Set configuration rather than passing it to the model class.
            model_config.reference_compile=False
            model=AutoModelForTokenClassification.from_pretrained(directory,local_files_only=True,
                config=model_config,trust_remote_code=False,use_safetensors=True,attn_implementation='sdpa')
            if model.config.id2label!=ID2LABEL or model.config.label2id!=LABEL2ID:
                raise BackendError('Loaded model labels differ from the verified pipeline.')
            model.to('cpu').float().eval().requires_grad_(False)
            self._directory,self._model=directory,model
        except BackendError:
            raise
        except Exception:
            raise BackendError('The CPU detector could not load. Contact the app owner.') from None

    def predict(self,text):
        validate_input(text)
        with self._lock:
            self._ready()
            started=time.perf_counter()
            try:
                from transformers import AutoTokenizer
                # A fresh tokenizer prevents persistent per-request BPE caches.
                tokenizer=AutoTokenizer.from_pretrained(self._directory,local_files_only=True,
                    use_fast=True,trust_remote_code=False)
                if not tokenizer.is_fast or tokenizer.padding_side!='right':
                    raise BackendError('Unsupported tokenizer configuration.')
                raw=native_predict(self._model,tokenizer,text,self.config)
                del tokenizer
                result=apply_policy({'text':text},raw,self.config['policy']['policy'])
                result.update(representation='native_spans',model=self.config['model_name'],
                    format=self.config['runtime_format'],policy=self.config['policy']['policy'],
                    raw_spans=raw['spans'],latency_s=time.perf_counter()-started,
                    raw=json.dumps({'spans':raw['spans']},ensure_ascii=False),
                    backend='CPU',model_revision=self.env.get('PII_ETTIN_REVISION','verified local bundle'))
                return result
            except BackendError:
                raise
            except Exception:
                raise BackendError('The CPU detector could not complete this request. No redacted result is provided.') from None

    def close(self):
        self._model=None
        self._directory=None
