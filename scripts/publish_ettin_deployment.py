"""Verify an exported Ettin bundle and append private assets before updating the existing Space."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ettin_backend import load_config,verify_directory
from publish_zerogpu import PROJECT_URL,MARKER,ensure_project_repo,commit_files,source_payload


def unpack_bundle(bundle,staging):
    config=load_config()
    bundle,staging=Path(bundle).resolve(),Path(staging).resolve()
    if staging.is_relative_to(ROOT):
        raise RuntimeError('Private model staging must be outside the public source directory.')
    if bundle.is_dir():
        return verify_directory(bundle,config)
    allowed=set(config['files'])|{'deployment_manifest.json'}
    with zipfile.ZipFile(bundle) as z:
        if set(z.namelist())!=allowed or len(z.namelist())!=len(allowed):
            raise RuntimeError('The bundle contains missing, duplicate or unexpected files.')
        for entry in z.infolist():
            limit=300*1024*1024 if entry.filename=='model.safetensors' else 10*1024*1024
            if entry.is_dir() or entry.file_size>limit or ((entry.external_attr>>16)&0o170000)==0o120000:
                raise RuntimeError('Unsafe or oversized bundle member.')
        manifest=json.loads(z.read('deployment_manifest.json'))
        if manifest.get('files')!=config['files'] or manifest.get('policy')!=config['policy']['policy']:
            raise RuntimeError('The bundle is not the approved run_2 model/policy.')
        directory=staging/'verified-ettin-model'
        directory.mkdir(parents=True,exist_ok=True)
        for name,expected in config['files'].items():
            target=directory/name
            temporary=directory/(name+'.partial')
            digest=hashlib.sha256()
            with z.open(name) as source,temporary.open('wb') as dest:
                for block in iter(lambda:source.read(1024*1024),b''):
                    digest.update(block)
                    dest.write(block)
            if digest.hexdigest()!=expected:
                temporary.unlink(missing_ok=True)
                raise RuntimeError('Bundle artifact checksum failed: '+name)
            temporary.replace(target)
    return verify_directory(directory,config)


def publish(api,space_id,private_repo,directory):
    config=load_config()
    directory=verify_directory(directory,config)
    owner=space_id.split('/')[0]
    if api.whoami()['name']!=owner or private_repo.split('/')[0]!=owner:
        raise RuntimeError('The authenticated user must own the deployment repositories.')
    space=api.space_info(space_id)
    runtime=api.get_space_runtime(space_id)
    hardware=getattr(runtime,'requested_hardware',None) or getattr(runtime,'hardware',None)
    if space.sdk!='gradio' or str(getattr(hardware,'value',hardware))!='zero-a10g':
        raise RuntimeError('Use the existing Gradio ZeroGPU Space. Hardware was not changed.')
    ensure_project_repo(api,space_id,'space',space)
    model=api.model_info(private_repo)
    if not model.private:
        raise RuntimeError('The model repository must remain private; nothing was uploaded.')
    ensure_project_repo(api,private_repo,'model',model)
    # Reuse the existing private project repo/read token. Existing Qwen revisions stay pinned.
    files={config['private_repo_prefix']+name:directory/name for name in config['files']}
    files[config['private_repo_prefix']+'deployment_manifest.json']=json.dumps({
        'project':PROJECT_URL,'files':config['files'],'policy':config['policy']['policy']}).encode()
    model=api.model_info(private_repo)
    if not model.private:
        raise RuntimeError('The private artifact repository visibility changed before upload.')
    model_commit=commit_files(api,private_repo,'model',files,model.sha,message='Add verified private Ettin run_2 + SIN policy assets')
    api.add_space_variable(space_id,key='PII_ETTIN_REPO_ID',value=private_repo)
    api.add_space_variable(space_id,key='PII_ETTIN_REVISION',value=model_commit.oid)
    current=api.space_info(space_id)
    source_commit=commit_files(api,space_id,'space',source_payload(),current.sha,message='Deploy Ettin CPU + approved SIN policy alongside Qwen ZeroGPU')
    return {'space':space_id,'source_commit':source_commit.oid,'private_model_repo':private_repo,
        'ettin_revision':model_commit.oid,'ettin_runtime':'CPU FP32 + fixed SIN policy',
        'qwen_revision_unchanged':True,'hardware_unchanged':'zero-a10g'}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--private-staging',type=Path,required=True)
    parser.add_argument('--space',default='mldscz/pii_detect_qwen_qlora')
    parser.add_argument('--private-repo',default='mldscz/qwen3-pii-v2-adapter')
    parser.add_argument('--publish',action='store_true')
    args=parser.parse_args()
    directory=unpack_bundle(args.bundle,args.private_staging)
    if args.publish:
        from huggingface_hub import HfApi
        result=publish(HfApi(),args.space,args.private_repo,directory)
    else:
        result={'verified':True,'publish':False,'model_files':list(load_config()['files']),
                'public_source_files':list(source_payload()),'space':args.space}
    print(json.dumps(result,indent=2))
