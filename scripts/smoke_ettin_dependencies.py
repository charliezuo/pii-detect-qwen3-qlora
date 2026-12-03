"""Real CPU/dependency smoke with a tiny RANDOM model; no trained accuracy claim."""
import os
from pathlib import Path
import sys

os.environ['TOKENIZERS_PARALLELISM']='false'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    import torch
    from tokenizers import Tokenizer,models,pre_tokenizers,processors
    from transformers import AutoModelForTokenClassification,ModernBertConfig,PreTrainedTokenizerFast
    from ettin_backend import CompleteWindowTokenizer,load_config,native_predict
    from ettin_core import BIO_LABELS,ID2LABEL,LABEL2ID,encode_windows
    vocab={'[PAD]':0,'[UNK]':1,'[CLS]':2,'[SEP]':3,'ordinary':4,'note':5}
    raw=Tokenizer(models.WordLevel(vocab,unk_token='[UNK]'))
    raw.pre_tokenizer=pre_tokenizers.Whitespace()
    raw.post_processor=processors.TemplateProcessing(single='[CLS] $A [SEP]',
        special_tokens=[('[CLS]',2),('[SEP]',3)])
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token='[UNK]',
                                    pad_token='[PAD]',cls_token='[CLS]',sep_token='[SEP]')
    config=load_config()
    text=('ordinary note '*350).strip()
    assert len(text.encode())<=config['max_input_bytes']
    features,offsets,_,_=encode_windows(CompleteWindowTokenizer(tokenizer),{'text':text,'spans':[]},512,128)
    assert len(offsets)==700 and len(features)==2
    assert {p for f in features for p in f['positions'] if p is not None}==set(range(700))
    tiny=ModernBertConfig(vocab_size=len(vocab),hidden_size=32,intermediate_size=64,
        num_hidden_layers=2,num_attention_heads=4,max_position_embeddings=1024,local_attention=64,
        pad_token_id=0,cls_token_id=2,sep_token_id=3,num_labels=len(BIO_LABELS),
        bos_token_id=2,eos_token_id=3,
        id2label=ID2LABEL,label2id=LABEL2ID)
    tiny.reference_compile=False
    torch.set_num_threads(2)
    torch.manual_seed(123)
    model=AutoModelForTokenClassification.from_config(tiny,attn_implementation='sdpa').float().eval()
    result=native_predict(model,tokenizer,text,config)
    assert result['valid'] and result['input_tokens']==700 and result['chunks']==2
    print('PASS: actual CPU ModernBERT token-classification forward and complete overlapping windows. Tiny random fixture only; no trained model/data download or accuracy claim.')


if __name__=='__main__':
    main()
