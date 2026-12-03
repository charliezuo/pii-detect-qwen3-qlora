"""Build a tiny CPU-only notebook that exports the Drive-only approved model bundle."""
import base64
import argparse
import hashlib
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]


def build():
    config=json.loads((ROOT/'configs/ettin_deployment.json').read_text())
    # Match exactly the calibration writer's canonical UTF-8 bytes.
    policy=json.dumps(config['policy'],ensure_ascii=False,indent=2,allow_nan=False).encode()
    assert hashlib.sha256(policy).hexdigest()==config['files']['decoder_policy.json']
    cells=[]
    def add(kind,content):
        source=textwrap.dedent(content).strip()+'\n'
        cell={'cell_type':kind,'id':hashlib.sha256((str(len(cells))+source).encode()).hexdigest()[:12],
              'metadata':{},'source':source.splitlines(keepends=True)}
        if kind=='code':
            cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    add('markdown','''
        # Export the approved Ettin deployment bundle

        Run this notebook in a **Colab CPU runtime**. It mounts your Drive, verifies the selected
        run_2 inference files against the approved hashes, and downloads one model ZIP with the
        approved SIN policy. It performs no training, model inference, final evaluation or HF upload.

        Keep the ZIP private. Return its local file path to continue the deployment. The bundle
        includes weights/tokenizer/policy only; prepared data, predictions, optimizer checkpoints,
        tokens and training_args.bin are excluded. If your run_2 folder has moved, adjust SOURCE.
    ''')
    add('code','''
        from google.colab import drive,files
        from pathlib import Path
        drive.mount("/content/drive")
        SOURCE=Path("/content/drive/MyDrive/pii_ettin_v2_runs/run_2/model")
        OUTPUT=Path("/content/ettin_run2_policy_deployment.zip")
    ''')
    add('code',textwrap.dedent('''
        import base64
        import hashlib
        import json
        import zipfile
    ''')+'\nEXPECTED='+repr(config['files'])+'\nPOLICY_BYTES=base64.b64decode('+repr(base64.b64encode(policy).decode())+')\n'+textwrap.dedent('''
        def sha(path):
            h=hashlib.sha256()
            with path.open("rb") as source:
                for block in iter(lambda:source.read(1024*1024),b""):
                    h.update(block)
            return h.hexdigest()
        for name,expected in EXPECTED.items():
            actual=hashlib.sha256(POLICY_BYTES).hexdigest() if name=="decoder_policy.json" else sha(SOURCE/name)
            if actual!=expected:
                raise RuntimeError("Source file differs from the approved run_2 artifact: "+name)
        manifest={"schema":1,"model":"Ettin-68M run_2 checkpoint 800",
                  "policy":"assemble_negative_context","files":EXPECTED}
        with zipfile.ZipFile(OUTPUT,"w",zipfile.ZIP_DEFLATED) as archive:
            for name in EXPECTED:
                if name=="decoder_policy.json":
                    archive.writestr(name,POLICY_BYTES)
                else:
                    archive.write(SOURCE/name,arcname=name)
            archive.writestr("deployment_manifest.json",json.dumps(manifest,indent=2))
        print("Verified private deployment bundle:",OUTPUT.name)
        files.download(str(OUTPUT))
    '''))
    return {'cells':cells,'metadata':{'colab':{'name':'05_export_ettin_deployment.ipynb','provenance':[]},
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    path=ROOT/'notebooks/05_export_ettin_deployment.ipynb'
    expected=json.dumps(build(),ensure_ascii=False,indent=1)+'\n'
    if args.check:
        if path.read_text(encoding='utf-8')!=expected:
            raise SystemExit('Export notebook is stale; rebuild it first.')
        print('PASS: clean deterministic deployment-export notebook.')
    else:
        path.write_text(expected,encoding='utf-8')
        print(path.name)
