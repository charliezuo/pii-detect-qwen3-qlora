"""Exercise the combined Gradio HTTP contract with deterministic test engines only."""
import argparse
import os
from pathlib import Path
import socket
import sys

os.environ['GRADIO_ANALYTICS_ENABLED']='False'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from deployment_app import build_app,launch_options


class NativeFixture:
    configured=True
    def predict(self,text):
        start=text.find('a@example.org')
        spans=[] if start<0 else [{'start':start,'end':start+13,'label':'EMAIL'}]
        return {'representation':'native_spans','spans':spans,'valid':text!='invalid',
                'needs_review':text=='review','raw':'{}','policy':'assemble_negative_context'}


class QwenFixture:
    configured=True
    def predict(self,text):
        return {'raw':'{"entities":[{"label":"EMAIL","text":"a@example.org"}]}'}


def main(private_check=None):
    import httpx
    from gradio_client import Client
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    app=build_app({'ettin':NativeFixture(),'qwen':QwenFixture()})
    blocked=[str(private_check.resolve())] if private_check else []
    try:
        app.launch(server_name='127.0.0.1',server_port=port,prevent_thread_lock=True,
                   blocked_paths=blocked,**launch_options())
        url=f'http://127.0.0.1:{port}'
        client=Client(url,verbose=False)
        text='Email a@example.org; repeat a@example.org.'
        native=client.predict(text,'ettin',api_name='/detect')
        assert 'Detected 1' in native[0] and native[3].count('a@example.org')==1,native
        qwen=client.predict(text,'qwen',api_name='/detect')
        assert 'Detected 2' in qwen[0] and 'a@example.org' not in qwen[3],qwen
        for text,status in [('review','needs_review'),('invalid','needs_review'),
                            ('empty','no_entities_detected'),('x'*5121,'not_processed')]:
            result=client.predict(text,'ettin',api_name='/detect')
            assert result[5]['status']==status and result[3]=='',result
        from gradio_client.exceptions import AppError
        try:
            client.predict('fixture','missing',api_name='/detect')
            raise AssertionError('Unsupported detector should be rejected by Gradio.')
        except AppError:
            pass
        if private_check:
            response=httpx.get(url+'/gradio_api/file='+private_check.resolve().as_posix())
            assert response.status_code in (403,404),response.status_code
            assert private_check.read_text() not in response.text
        print('PASS: combined Gradio HTTP/queue API, engine selection, native occurrence offsets, review/empty/invalid handling, input limit and blocked-file check. Test fixtures only; no model accuracy claim.')
    finally:
        app.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-check',type=Path)
    main(parser.parse_args().private_check)
