"""Private stdin/stdout CPU worker; never log text, predictions or credentials."""
import json
import os
import sys

# Set device visibility before importing any inference library.
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HIP_VISIBLE_DEVICES']=''
from ettin_backend import EttinEngine


def main():
    engine=EttinEngine()
    print(json.dumps({'ready':True,'protocol':1}),flush=True)
    try:
        for line in sys.stdin:
            request=None
            try:
                request=json.loads(line)
                result=engine.predict(request['text'])
                response={'id':request['id'],'result':result}
            except Exception:
                response={'id':request.get('id') if isinstance(request,dict) else None,'error':'inference_failed'}
            print(json.dumps(response,ensure_ascii=True,allow_nan=False),flush=True)
            del request,response,line
    finally:
        engine.close()


if __name__=='__main__':
    main()
