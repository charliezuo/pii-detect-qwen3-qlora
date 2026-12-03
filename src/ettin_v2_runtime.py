"""Version-two data, training, and explicitly gated final evaluation.

Reuses the frozen v1 tokenizer/offset decoder; never changes historical v1 files.
"""
from collections import Counter
import csv
import json
from pathlib import Path
import random
import time

from pii_core import LABELS, assert_disjoint, coverage, digest, select_balanced
from ettin_core import (BIO_LABELS, ID2LABEL, LABEL2ID, behavioral_rows, decode_bio,
                        encode_windows, new_fixture_rows, regex_spans, score_spans, span_report)
from ettin_runtime import (cpu_benchmark, file_sha, load_english, model_digest, model_features,
                           precision_config, predict, remove_near, setup, write_json)
from ettin_v2_fixtures import FORMATS, fixture_audit, long_rows, short_rows, sin_metrics


def replay_v1(candidates, historical):
    """Reconstruct inspected v1 selections and verify their archived whole-data hash."""
    cfg = historical['config']
    pools = {s: [r for r in candidates if r['split']==s] for s in ('train','dev','test')}
    test = select_balanced(pools['test'], cfg['hf_test'], cfg['seed'])
    dev_pool, _ = remove_near(pools['dev'], test)
    dev = select_balanced(dev_pool, cfg['hf_dev'], cfg['seed']+1)
    train_pool, _ = remove_near(pools['train'], test+dev)
    train = select_balanced(train_pool, cfg['hf_train'], cfg['seed']+2)
    data = {s: rows+new_fixture_rows(s, cfg['synthetic_'+s], cfg['seed'])
            for s,rows in (('train',train),('dev',dev),('test',test))}
    data['challenge'] = behavioral_rows()
    random.Random(cfg['seed']).shuffle(data['train'])
    actual = digest(json.dumps(data, sort_keys=True, ensure_ascii=False))
    if actual != historical['prepared_data_sha256']:
        raise RuntimeError('Historical replay hash mismatch: '+historical['run_name'])
    return data


def select_data(candidates, config, reference):
    historical, inspected, replay_audits = [], set(), []
    for run in reference['historical_runs']:
        data = replay_v1(candidates, run)
        historical.extend(r for split in ('train','dev','test') for r in data[split]
                          if r['provenance']=='hf_english')
        inspected.update(r['group'] for split in ('dev','test') for r in data[split]
                         if r['provenance']=='hf_english')
        replay_audits.append({'run_name':run['run_name'], 'exact_prepared_data_hash_match':True})
    fresh = [r for r in candidates if r['group'] not in inspected]
    pools = {s: [r for r in fresh if r['split']==s] for s in ('train','dev','test')}
    # A mode-independent final set comes first. Old model-training buckets never enter it.
    final_pool, historical_near_drop = remove_near(pools['test'], historical)
    final = select_balanced(final_pool, config['hf_final'], config['final_seed'])
    final_groups = {r['group'] for r in final}
    selection_pool = [r for r in pools['test'] if r['group'] not in final_groups]
    selection_pool, selection_drop = remove_near(selection_pool, final)
    selection = select_balanced(selection_pool, config['hf_test'], config['seed'])
    # Final and selection are both from the original test bucket; relabel only final membership.
    final = [{**r, 'split':'final'} for r in final]
    dev_pool, dev_drop = remove_near(pools['dev'], final+selection)
    dev = select_balanced(dev_pool, config['hf_dev'], config['seed']+1)
    train_pool, train_drop = remove_near(pools['train'], final+selection+dev)
    train = select_balanced(train_pool, config['hf_train'], config['seed']+2)
    data = {'train':train, 'dev':dev, 'test':selection, 'final':final}
    for split in data:
        if len(data[split]) != config['hf_'+split]:
            raise RuntimeError('Insufficient fresh HF data for '+split)
        # Final fixtures use a fixed seed and counts across smoke/full modes.
        seed = config['final_seed'] if split=='final' else config['seed']
        data[split] += short_rows(split, config['synthetic_'+split], seed)
        data[split] += long_rows(split, config['long_'+split], seed)
    data['challenge'] = behavioral_rows()  # Explicitly inspected regression diagnostics.
    random.Random(config['seed']).shuffle(data['train'])
    assert_disjoint(data)
    return data, {'historical_replays':replay_audits,
        'additional_inspected_hf_groups_excluded':len(inspected),
        'near_template_rejections':{'final_against_history':historical_near_drop,
            'selection_against_final':selection_drop,'dev':dev_drop,'train':train_drop,'threshold':.85}}


def validate_fixture_coverage(data):
    audits = {}
    for split in ('train','dev','test','final'):
        generated = [r for r in data[split] if r['provenance']!='hf_english']
        audit = fixture_audit(generated)
        if set(audit['sin_formats']) != set(FORMATS):
            raise RuntimeError('Missing SIN format in '+split)
        if any(set(values) != set(FORMATS) for values in audit['sin_formats_by_template_family'].values()):
            raise RuntimeError('Template/format confounding detected in '+split)
        if audit['distinct_person_names'] < 20 or len(audit['email_domains']) != 5:
            raise RuntimeError('Insufficient generated name/domain diversity in '+split)
        if set(audit['sin_checksum']) != {'valid','invalid'}:
            raise RuntimeError('Missing stated invalid-checksum SIN cases in '+split)
        audits[split] = audit
    return audits


def prepare(config, reference, tokenizer, root):
    root = Path(root)
    path = root/'prepared_data.json'
    if path.exists():
        data = json.loads(path.read_text(encoding='utf-8'))
        audit = json.loads((root/'data_audit.json').read_text(encoding='utf-8'))
        if digest(json.dumps(data,sort_keys=True,ensure_ascii=False)) != audit['data_sha256']:
            raise RuntimeError('Frozen v2 data changed')
        assert_disjoint(data)
        validate_fixture_coverage(data)
        return data
    source = Path(__file__).resolve().parent
    for run in reference['historical_runs']:
        for name, expected in run['source_hashes'].items():
            if file_sha(source/name) != expected:
                raise RuntimeError('Historical v1 source changed: '+name)
    candidates, audit = load_english(config, reference)
    data, selection_audit = select_data(candidates, config, reference)
    audit.update(selection_audit)
    audit['fixtures'] = validate_fixture_coverage(data)
    audit['alignment'] = {}
    for split, rows in data.items():
        oracle, ambiguous, chunks, multi, rejections, kept = [], 0, 0, 0, 0, []
        for row in rows:
            if len(row['text'].encode('utf-8')) > config['max_input_bytes']:
                raise RuntimeError('Fixture exceeds app byte limit')
            features, offsets, labels, n_ambiguous = encode_windows(
                tokenizer,row,config['max_length'],config['stride'])
            if n_ambiguous and split=='train':
                rejections += 1
                continue
            if row.get('kind')=='long' and len(features) < 2:
                raise RuntimeError('Long fixture does not exercise multiple windows')
            ambiguous += n_ambiguous
            chunks += len(features)
            multi += len(features)>1
            kept.append(row)
            if split!='final':
                try:
                    pred = {'spans':decode_bio(row['text'], offsets, labels), 'valid':True}
                except ValueError:
                    pred = {'spans':[], 'valid':False, 'error':'oracle_boundary_conflict'}
                oracle.append(score_spans(row,pred))
        data[split] = kept
        audit['alignment'][split] = {'chunks':chunks,'multi_window_messages':multi,
            'ambiguous_tokens':ambiguous,'excluded_training_rows':rejections,
            'oracle_span_report':span_report(oracle) if split!='final' else None,
            'note':'Final labels are checked for token coverage; no final oracle/model score is exposed before opening.'}
    validate_fixture_coverage(data)
    assert_disjoint(data)
    audit.update(data_sha256=digest(json.dumps(data,sort_keys=True,ensure_ascii=False)),
        split_coverage={s:coverage(rows) for s,rows in data.items()},
        native_hf_sin_support=0,
        final_status='reserved; no model/regex predictions before explicit final evaluation',
        limitations='Generated/authored checks are not real-world evidence. Lexical grouping is not semantic independence.')
    if any(audit['split_coverage'][split]['entities'][label]==0
           for split in ('train','dev','test','final') for label in LABELS):
        raise RuntimeError('Missing entity support in v2 data')
    # Export only masked-template membership hashes, never messages or identifiers.
    membership = {s:sorted({r['group'] for r in rows if r['provenance']=='hf_english'})
                  for s,rows in data.items() if s in ('dev','test','final')}
    final_hash = digest(json.dumps(data['final'],sort_keys=True,ensure_ascii=False))
    write_json(root/'holdout_manifest.json',{'hf_groups':membership,'final_data_sha256':final_hash,
        'final_seed':config['final_seed'],'final_messages':len(data['final']),
        'note':'Fixed across smoke/full modes; final excluded from selection, checkpoints, regex and CPU checks.'})
    write_json(root/'final_status.json',{'status':'reserved','final_data_sha256':final_hash})
    write_json(path,data)
    write_json(root/'data_audit.json',audit)
    print(json.dumps({'coverage':audit['split_coverage'],'fixture_audit':audit['fixtures'],
                      'multi_window':{s:v['multi_window_messages'] for s,v in audit['alignment'].items()}},indent=2))
    return data


def report_for(rows, scored):
    report = span_report(scored)
    supported = [v['f1'] or 0 for v in report['per_entity'].values() if v['support']]
    report['entity_macro_f1'] = sum(supported)/len(supported) if supported else None
    report['sin_by_format'] = sin_metrics(rows,scored)
    return report


def evaluate_rows(model,tokenizer,rows,config,root=None,name=None):
    scored, predictions = [], []
    for row in rows:
        pred = predict(model,tokenizer,{**row,'spans':[]},config) if model is not None else {
            'spans':regex_spans(row['text']),'valid':True}
        scored.append(score_spans(row,pred))
        predictions.append({'id':row['id'],**pred})
    report = report_for(rows,scored)
    report['by_source'] = {}
    for provenance in sorted({r['provenance'] for r in rows}):
        pairs = [(r,s) for r,s in zip(rows,scored) if r['provenance']==provenance]
        report['by_source'][provenance] = report_for([r for r,_ in pairs],[s for _,s in pairs])
    if root is not None:
        directory = Path(root)/'private_results'
        directory.mkdir(exist_ok=True)
        for suffix,values in (('predictions',predictions),('scored',scored)):
            (directory/f'{name}_{suffix}.jsonl').write_text(
                ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in values),encoding='utf-8')
        write_json(Path(root)/(name+'_report.json'),report)
    return report,scored


def train(tokenizer,data,config,reference,root,evaluation_only=False):
    import torch
    from transformers import (AutoModelForTokenClassification,DataCollatorForTokenClassification,
                              Trainer,TrainingArguments,set_seed)
    from transformers.trainer_utils import get_last_checkpoint
    final, marker = root/'model', root/'training_complete.json'
    if marker.exists():
        complete = json.loads(marker.read_text(encoding='utf-8'))
        if not final.exists() or model_digest(final)!=complete['model_files']:
            raise RuntimeError('Completed model files changed')
        return AutoModelForTokenClassification.from_pretrained(final,local_files_only=True,
            attn_implementation='sdpa',reference_compile=False).to('cuda')
    if evaluation_only:
        raise RuntimeError('Evaluation-only requires a completed v2 model')
    set_seed(config['seed'])
    model = AutoModelForTokenClassification.from_pretrained(config['model_id'],
        revision=reference['model_revision'],num_labels=len(BIO_LABELS),id2label=ID2LABEL,
        label2id=LABEL2ID,attn_implementation='sdpa',reference_compile=False)
    for parameter in model.parameters():
        parameter.requires_grad_(True)

    class SpanTrainer(Trainer):
        def evaluate(self,eval_dataset=None,ignore_keys=None,metric_key_prefix='eval',**kwargs):
            metrics = super().evaluate(eval_dataset,ignore_keys=ignore_keys,
                                       metric_key_prefix=metric_key_prefix,**kwargs)
            report,_ = evaluate_rows(self.model,tokenizer,data['dev'],config)
            added = {metric_key_prefix+'_dev_macro_f1':report['entity_macro_f1'] or 0,
                     metric_key_prefix+'_dev_span_f1':report['entity_micro']['f1'] or 0}
            for label,values in report['per_entity'].items():
                for metric in ('precision','recall','f1'):
                    if values[metric] is not None:
                        added[f'{metric_key_prefix}_dev_{label}_{metric}'] = values[metric]
            for fmt,values in report['sin_by_format'].items():
                for metric in ('precision','recall','f1'):
                    if values[metric] is not None:
                        added[f'{metric_key_prefix}_dev_SIN_{fmt}_{metric}'] = values[metric]
            metrics.update(added)
            self.log(added)
            write_json(root/'latest_dev_report.json',report)
            return metrics

    args = TrainingArguments(output_dir=str(root/'checkpoints'),learning_rate=config['learning_rate'],
        weight_decay=.01,warmup_ratio=.1,lr_scheduler_type='linear',num_train_epochs=config['epochs'],
        max_steps=config['max_steps'],per_device_train_batch_size=config['train_batch_size'],
        per_device_eval_batch_size=4,gradient_accumulation_steps=config['gradient_accumulation_steps'],
        eval_strategy='steps',save_strategy='steps',eval_steps=config['eval_steps'],save_steps=config['eval_steps'],
        load_best_model_at_end=True,metric_for_best_model='dev_macro_f1',greater_is_better=True,
        save_total_limit=2,logging_steps=5,report_to='none',push_to_hub=False,seed=config['seed'],
        data_seed=config['seed'],dataloader_num_workers=0,eval_accumulation_steps=8,
        gradient_checkpointing=True,optim='adamw_torch',save_safetensors=True,**precision_config())
    trainer = SpanTrainer(model=model,args=args,train_dataset=model_features(tokenizer,data['train'],config),
        eval_dataset=model_features(tokenizer,data['dev'],config),
        data_collator=DataCollatorForTokenClassification(tokenizer,pad_to_multiple_of=8),processing_class=tokenizer)
    checkpoint = get_last_checkpoint(str(root/'checkpoints')) if (root/'checkpoints').exists() else None
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(final))
    tokenizer.save_pretrained(final)
    write_json(final/'inference_config.json',{'max_length':config['max_length'],'stride':config['stride'],
        'max_input_bytes':config['max_input_bytes'],'id2label':ID2LABEL,
        'decoder':'v1 mean overlap logits; BIO repair; whitespace trim; shared component policy',
        'experiment_version':'ettin-pii-v2'})
    write_json(root/'training_history.json',trainer.state.log_history)
    write_json(marker,{'training_metrics':result.metrics,'wall_seconds_this_session':time.perf_counter()-started,
        'peak_cuda_allocated_gib':torch.cuda.max_memory_allocated()/1024**3,
        'best_checkpoint':trainer.state.best_model_checkpoint,'best_dev_macro_f1':trainer.state.best_metric,
        'selection_metric':'development macro F1 across five supported entity types',
        'global_step':trainer.state.global_step,'all_parameters_trainable':True,
        'trainable_parameters':sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
        'model_files':model_digest(final)})
    # This is the selected model's dev report, not the last periodic evaluation.
    evaluate_rows(trainer.model,tokenizer,data['dev'],config,root,'selected_dev')
    return trainer.model


def evaluate_suites(model,tokenizer,data,config,root,tag='gpu',split='test'):
    if split!='test':
        raise RuntimeError('Use the explicit final-evaluation gate for final data')
    suites = {source:[r for r in data['test'] if r['provenance']==source]
              for source in sorted({r['provenance'] for r in data['test']})}
    suites['inspected_v1_regression'] = data['challenge']
    reports = {}
    for name,rows in suites.items():
        report,scored = evaluate_rows(model,tokenizer,rows,config,root,tag+'_'+name)
        if name=='inspected_v1_regression':
            pairs = [(r,s) for r,s in zip(rows,scored) if 'pair' in r]
            report['paired_instruction_diagnostics'] = {label:{str(r['variant']):{
                k:s[k] for k in ('tp','fp','fn','message_has_leak','exact_match')}
                for r,s in pairs if r['pair']==label} for label in ('SIN','EMAIL','DRIVER_LICENSE')}
        reports[name] = report
        print(name,json.dumps({'f1':report['entity_micro']['f1'],'macro_f1':report['entity_macro_f1'],
                              'SIN_formats':report['sin_by_format']}))
    write_json(root/(tag+'_report.json'),reports)
    with (root/(tag+'_per_entity.csv')).open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=['suite','label','precision','recall','f1','support','tp','fp','fn','redaction_misses','redaction_miss_rate'])
        writer.writeheader()
        for name,report in reports.items():
            for label,values in report['per_entity'].items():
                writer.writerow({'suite':name,'label':label,**values})
    return reports


def evaluate_final(model,tokenizer,data,config,root,enabled=False):
    if not enabled:
        return {'status':'reserved; final evaluation disabled'}
    if config['mode']!='full':
        raise RuntimeError('Do not open the final holdout during a smoke run')
    identity = {'model_files':model_digest(root/'model'),
        'final_data_sha256':digest(json.dumps(data['final'],sort_keys=True,ensure_ascii=False)),
        'manifest_sha256':file_sha(root/'manifest.json')}
    started = root/'final_evaluation_started.json'
    if started.exists() and json.loads(started.read_text())!=identity:
        raise RuntimeError('Final holdout was already opened for a different model/data/manifest')
    if (root/'final_report.json').exists():
        if not started.exists():
            raise RuntimeError('Final report has no matching evaluation identity')
        return json.loads((root/'final_report.json').read_text())
    write_json(started,identity)
    reports = {}
    for source in sorted({r['provenance'] for r in data['final']}):
        rows = [r for r in data['final'] if r['provenance']==source]
        reports[source] = {}
        for tag,backend in (('model',model),('regex',None)):
            report,_ = evaluate_rows(backend,tokenizer,rows,config,root,'final_'+tag+'_'+source)
            reports[source][tag] = report
    write_json(root/'final_report.json',reports)
    write_json(root/'final_status.json',{'status':'opened; do not tune further against these results',**identity})
    return reports


def export_summary(root,destination):
    import zipfile
    required = {'manifest.json','data_audit.json','holdout_manifest.json','final_status.json',
                'training_complete.json','gpu_report.json','gpu_per_entity.csv',
                'regex_report.json','regex_per_entity.csv','selected_dev_report.json'}
    optional = {'training_history.json','latest_dev_report.json','cpu_report.json','cpu_per_entity.csv',
                'cpu_latency.json','final_report.json','final_evaluation_started.json'}
    missing = [name for name in sorted(required) if not (root/name).exists()]
    if missing:
        raise RuntimeError('Incomplete v2 summary: '+', '.join(missing))
    with zipfile.ZipFile(destination,'w',zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(required|optional):
            if (root/name).exists():
                archive.write(root/name,arcname=name)
    print('Aggregate summary:',destination)
    return str(destination)
