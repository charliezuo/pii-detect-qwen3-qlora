"""Full fine-tuning and evaluation for Ettin; imports GPU libraries lazily."""
from collections import Counter, defaultdict
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import re
import time

from pii_core import (LABELS, POLICY_VERSION, RAW_MAP, SYSTEM_PROMPT, assert_disjoint,
                      coverage, digest, normalize_hf, select_balanced, spans_of)
from ettin_core import (BIO_LABELS, ID2LABEL, LABEL2ID, behavioral_rows, decode_bio,
                        encode_windows, new_fixture_rows, regex_spans, score_spans, span_report)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def setup(config, reference, source_root, output_root, evaluation_only=False):
    import torch
    from transformers import set_seed
    if not torch.cuda.is_available():
        raise RuntimeError('Choose a Colab GPU runtime. Training on the laptop CPU is not the intended workflow.')
    set_seed(config['seed'])
    source_root = Path(source_root)
    root = Path(output_root) / config['run_name']
    root.mkdir(parents=True, exist_ok=True)
    code = {p.name: file_sha(p) for p in sorted(source_root.glob('*.py'))}
    environment = {'packages': {p: importlib.metadata.version(p) for p in (
        'torch', 'transformers', 'accelerate', 'huggingface-hub', 'tokenizers', 'safetensors')},
        'gpu': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda,
        'gpu_memory_gib': torch.cuda.get_device_properties(0).total_memory / 1024**3}
    identity = {'config': config, 'reference': reference, 'code': code,
                'policy_hash': digest(SYSTEM_PROMPT), 'policy_version': POLICY_VERSION,
                'environment': environment}
    path = root / 'manifest.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))['identity'] != identity:
            raise RuntimeError('Configuration, code, reference or environment changed. Use a new RUN_NAME.')
    else:
        if evaluation_only:
            raise RuntimeError('Evaluation-only requires an existing completed run.')
        write_json(path, {'identity': identity, 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    print(json.dumps({'run_directory': str(root), **environment}, indent=2))
    return root


def load_english(config, reference):
    from huggingface_hub import HfApi, hf_hub_download
    files = sorted(f for f in HfApi().list_repo_files(config['dataset_id'], repo_type='dataset',
                                                     revision=reference['dataset_revision'])
                   if f.startswith('data/') and f.endswith('.jsonl') and 'english' in f.lower())
    if not files:
        raise RuntimeError('Pinned English JSONL files not found; inspect dataset schema.')
    rows, counts, seen, raw_counts = [], Counter(), set(), Counter()
    blocked = set(reference['previously_inspected_hf_groups'])
    for filename in files:
        path = hf_hub_download(config['dataset_id'], filename, repo_type='dataset',
                               revision=reference['dataset_revision'])
        with open(path, encoding='utf-8') as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                counts['raw'] += 1
                try:
                    raw = json.loads(line)
                    row = normalize_hf(raw, f'{filename}:{i}')
                except (ValueError, TypeError, KeyError):
                    counts['invalid_annotation'] += 1
                    continue
                if row is None:
                    counts['non_english'] += 1
                    continue
                raw_counts.update(row['raw_labels'])
                text_hash = digest(re.sub(r'\s+', ' ', row['text']).strip())
                if text_hash in seen:
                    counts['duplicate'] += 1
                    continue
                seen.add(text_hash)
                if row['group'] in blocked:
                    counts['previously_inspected_group'] += 1
                    continue
                if 'SOCIALNUMBER' in row['raw_labels'] and re.search(
                        r'(?i)\bSIN\b|S\.I\.N\.|social[ -]insurance', row['text']):
                    counts['ambiguous_canadian_annotation'] += 1
                    continue
                if len(row['text'].encode('utf-8')) > config['max_input_bytes']:
                    counts['above_app_byte_limit'] += 1
                    continue
                rows.append(row)
    if not rows or counts['invalid_annotation'] / max(1, counts['raw']) > .05:
        raise RuntimeError('Dataset annotation audit failed; do not train.')
    return rows, {'counts': dict(counts), 'raw_label_counts': dict(raw_counts), 'files': files,
                  'mapping': RAW_MAP, 'native_hf_sin_support': 0,
                  'sin_note': 'Generic SOCIALNUMBER is never automatically relabeled Canadian SIN.'}


def _shingles(template):
    words = template.split()
    return {tuple(words[i:i+5]) for i in range(max(0, len(words)-4))}


def remove_near(candidates, protected, threshold=.85):
    protected_sets, inverted = [], defaultdict(set)
    for row in protected:
        sh = _shingles(row['template'])
        index = len(protected_sets)
        protected_sets.append(sh)
        for item in sh:
            inverted[item].add(index)
    kept, dropped = [], 0
    for row in candidates:
        sh = _shingles(row['template'])
        possible = set().union(*(inverted[item] for item in sh)) if sh else set()
        if any(len(sh & protected_sets[j]) / len(sh | protected_sets[j]) >= threshold
               for j in possible if sh and protected_sets[j]):
            dropped += 1
        else:
            kept.append(row)
    return kept, dropped


def prepare(config, reference, tokenizer, root):
    path = root / 'prepared_data.json'
    audit_path = root / 'data_audit.json'
    if path.exists():
        data = json.loads(path.read_text(encoding='utf-8'))
        audit = json.loads(audit_path.read_text(encoding='utf-8'))
        if digest(json.dumps(data, sort_keys=True, ensure_ascii=False)) != audit['data_sha256']:
            raise RuntimeError('Frozen prepared data changed.')
        assert_disjoint(data)
        return data
    candidates, audit = load_english(config, reference)
    # Preserve the v2 masked-template bucket rule: old Qwen training groups cannot enter this test.
    pools = {s: [r for r in candidates if r['split'] == s] for s in ('train', 'dev', 'test')}
    test = select_balanced(pools['test'], config['hf_test'], config['seed'])
    dev_pool, dev_drop = remove_near(pools['dev'], test)
    dev = select_balanced(dev_pool, config['hf_dev'], config['seed']+1)
    train_pool, train_drop = remove_near(pools['train'], test+dev)
    train = select_balanced(train_pool, config['hf_train'], config['seed']+2)
    data = {'train': train, 'dev': dev, 'test': test}
    for split in data:
        if len(data[split]) != config['hf_'+split]:
            raise RuntimeError('Insufficient HF rows for '+split+'; inspect audit, do not silently shrink.')
        data[split] += new_fixture_rows(split, config['synthetic_'+split])
    data['challenge'] = behavioral_rows()
    audit['alignment'] = {}
    for split, rows in data.items():
        oracle, ambiguous, rejected, chunks = [], 0, [], 0
        keep = []
        for row in rows:
            features, offsets, labels, n_ambiguous = encode_windows(
                tokenizer, row, config['max_length'], config['stride'])
            if n_ambiguous and split == 'train':
                rejected.append(row['id'])
                continue
            ambiguous += n_ambiguous
            chunks += len(features)
            try:
                spans = decode_bio(row['text'], offsets, labels)
                prediction = {'spans': spans, 'valid': True}
            except ValueError:
                prediction = {'spans': [], 'valid': False, 'error': 'oracle_token_boundary_conflict'}
            oracle.append(score_spans(row, prediction))
            keep.append(row)
        data[split] = keep
        audit['alignment'][split] = {'chunks': chunks, 'ambiguous_tokens': ambiguous,
            'ambiguous_training_rows_excluded': len(rejected), 'oracle_span_report': span_report(oracle),
            'note': 'Gold BIO labels decoded through the tokenizer; this diagnoses token-boundary limits, not model accuracy.'}
    random.Random(config['seed']).shuffle(data['train'])
    assert_disjoint(data)
    audit.update(data_sha256=digest(json.dumps(data, sort_keys=True, ensure_ascii=False)),
                 split_coverage={s: coverage(rows) for s, rows in data.items()},
                 near_template_rejections={'train': train_drop, 'dev': dev_drop, 'threshold': .85},
                 freshness_note='Prior inspected HF dev/test template groups excluded. Synthetic and authored checks are not independent real-message evidence.',
                 limitations='Five-word lexical similarity does not guarantee semantic independence. Generated licence identifiers are illustrative.')
    for split in ('train', 'dev', 'test'):
        if any(audit['split_coverage'][split]['entities'][label] == 0 for label in LABELS):
            raise RuntimeError('Missing label support in '+split)
    write_json(path, data)
    write_json(audit_path, audit)
    print(json.dumps(audit['split_coverage'], indent=2))
    return data


def model_features(tokenizer, rows, config):
    return [{key: f[key] for key in ('input_ids', 'attention_mask', 'labels')}
            for row in rows for f in encode_windows(tokenizer, row, config['max_length'], config['stride'])[0]]


def precision_config():
    import torch
    if not torch.cuda.is_available():
        return {'bf16': False, 'fp16': False}
    try:
        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        bf16 = torch.cuda.get_device_capability()[0] >= 8
    return {'bf16': bf16, 'fp16': not bf16}


def predict(model, tokenizer, row, config):
    import torch
    from contextlib import nullcontext
    device = next(model.parameters()).device
    if device.type == 'cuda':
        torch.cuda.synchronize()
    started = time.perf_counter()
    was_training = model.training
    try:
        if len(row['text'].encode('utf-8')) > config['max_input_bytes']:
            raise ValueError('input_byte_limit')
        features, offsets, _, _ = encode_windows(tokenizer, row, config['max_length'], config['stride'])
        sums = torch.zeros(len(offsets), len(BIO_LABELS), dtype=torch.float32)
        counts = torch.zeros(len(offsets), 1, dtype=torch.float32)
        model.eval()
        precision = precision_config()
        dtype = torch.bfloat16 if precision['bf16'] else torch.float16
        with torch.inference_mode():
            for start in range(0, len(features), config['inference_batch_size']):
                batch = features[start:start+config['inference_batch_size']]
                inputs = tokenizer.pad([{k: f[k] for k in ('input_ids', 'attention_mask')}
                                        for f in batch], return_tensors='pt').to(device)
                context = torch.autocast('cuda', dtype=dtype) if device.type == 'cuda' else nullcontext()
                with context:
                    logits = model(**inputs).logits.float().cpu()
                for j, feature in enumerate(batch):
                    positions = feature['positions']
                    local = [i for i, p in enumerate(positions) if p is not None]
                    global_positions = [positions[i] for i in local]
                    sums[global_positions] += logits[j, local]
                    counts[global_positions] += 1
        if not bool(torch.isfinite(sums).all()) or bool((counts == 0).any()):
            raise ValueError('nonfinite_or_incomplete_prediction')
        spans = decode_bio(row['text'], offsets, (sums/counts).argmax(-1).tolist())
        if device.type == 'cuda':
            torch.cuda.synchronize()
        return {'spans': spans, 'valid': True, 'error': None,
                'latency_s': time.perf_counter()-started, 'input_tokens': len(offsets), 'chunks': len(features)}
    except (ValueError, RuntimeError) as exc:
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        return {'spans': [], 'valid': False, 'error': type(exc).__name__,
                'latency_s': time.perf_counter()-started}
    finally:
        model.train(was_training)


def evaluate_rows(model, tokenizer, rows, config, root=None, name=None):
    scored, predictions = [], []
    for row in rows:
        pred = predict(model, tokenizer, row, config) if model is not None else {
            'spans': regex_spans(row['text']), 'valid': True}
        scored.append(score_spans(row, pred))
        predictions.append({'id': row['id'], **pred})
    report = span_report(scored)
    if root is not None:
        directory = Path(root) / 'private_results'
        directory.mkdir(exist_ok=True)
        for suffix, values in (('predictions', predictions), ('scored', scored)):
            path = directory / f'{name}_{suffix}.jsonl'
            path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in values), encoding='utf-8')
        write_json(Path(root) / f'{name}_report.json', report)
    return report, scored


def model_digest(directory):
    return {p.name: file_sha(p) for p in sorted(Path(directory).iterdir()) if p.is_file()}


def train(tokenizer, data, config, reference, root, evaluation_only=False):
    import torch
    from transformers import (AutoModelForTokenClassification, DataCollatorForTokenClassification,
                              Trainer, TrainingArguments, set_seed)
    from transformers.trainer_utils import get_last_checkpoint
    final = root / 'model'
    marker = root / 'training_complete.json'
    if marker.exists():
        complete = json.loads(marker.read_text(encoding='utf-8'))
        if not final.exists() or model_digest(final) != complete['model_files']:
            raise RuntimeError('Completed model files changed or are missing.')
        return AutoModelForTokenClassification.from_pretrained(
            final, local_files_only=True, attn_implementation='sdpa', reference_compile=False).to('cuda')
    if evaluation_only:
        raise RuntimeError('No completed model found; evaluation-only never starts training.')
    set_seed(config['seed'])
    model = AutoModelForTokenClassification.from_pretrained(config['model_id'],
        revision=reference['model_revision'], num_labels=len(BIO_LABELS),
        id2label=ID2LABEL, label2id=LABEL2ID, attn_implementation='sdpa', reference_compile=False)
    for parameter in model.parameters():
        parameter.requires_grad_(True)

    class SpanTrainer(Trainer):
        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix='eval', **kwargs):
            metrics = super().evaluate(eval_dataset, ignore_keys=ignore_keys,
                                       metric_key_prefix=metric_key_prefix, **kwargs)
            report, _ = evaluate_rows(self.model, tokenizer, data['dev'], config)
            metrics[metric_key_prefix+'_dev_span_f1'] = report['entity_micro']['f1'] or 0.0
            metrics[metric_key_prefix+'_dev_recall'] = report['entity_micro']['recall'] or 0.0
            self.log({k: v for k, v in metrics.items() if 'dev_' in k})
            write_json(root / 'latest_dev_report.json', report)
            return metrics

    args = TrainingArguments(output_dir=str(root/'checkpoints'),
        learning_rate=config['learning_rate'], weight_decay=.01, warmup_ratio=.1,
        lr_scheduler_type='linear', num_train_epochs=config['epochs'], max_steps=config['max_steps'],
        per_device_train_batch_size=config['train_batch_size'], per_device_eval_batch_size=4,
        gradient_accumulation_steps=config['gradient_accumulation_steps'],
        eval_strategy='steps', save_strategy='steps',
        eval_steps=config['eval_steps'], save_steps=config['eval_steps'], load_best_model_at_end=True,
        metric_for_best_model='dev_span_f1', greater_is_better=True, save_total_limit=2,
        logging_steps=5, report_to='none', push_to_hub=False, seed=config['seed'],
        data_seed=config['seed'], dataloader_num_workers=0, eval_accumulation_steps=8,
        gradient_checkpointing=True, optim='adamw_torch', save_safetensors=True,
        **precision_config())
    trainer = SpanTrainer(model=model, args=args, train_dataset=model_features(tokenizer, data['train'], config),
                          eval_dataset=model_features(tokenizer, data['dev'], config),
                          data_collator=DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8),
                          processing_class=tokenizer,
                          preprocess_logits_for_metrics=lambda logits, labels: logits.argmax(-1))
    checkpoint_root = root / 'checkpoints'
    checkpoint = get_last_checkpoint(str(checkpoint_root)) if checkpoint_root.exists() else None
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(final))
    tokenizer.save_pretrained(final)
    write_json(final/'inference_config.json', {'max_length': config['max_length'], 'stride': config['stride'],
        'max_input_bytes': config['max_input_bytes'], 'id2label': ID2LABEL,
        'decoder': 'mean overlap logits; BIO orphan-I repair; whitespace trim; shared component merging'})
    write_json(root/'training_history.json', trainer.state.log_history)
    write_json(marker, {'training_metrics': result.metrics, 'wall_seconds_this_session': time.perf_counter()-started,
        'peak_cuda_allocated_gib': torch.cuda.max_memory_allocated()/1024**3,
        'best_checkpoint': trainer.state.best_model_checkpoint, 'best_dev_span_f1': trainer.state.best_metric,
        'global_step': trainer.state.global_step, 'all_parameters_trainable': True,
        'trainable_parameters': sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
        'model_files': model_digest(final)})
    return trainer.model


def evaluate_suites(model, tokenizer, data, config, root, tag='gpu'):
    suites = {'hf_test': [r for r in data['test'] if r['provenance']=='hf_english'],
              'canadian_generated_test': [r for r in data['test'] if r['provenance']=='synthetic_canadian']}
    for provenance in sorted({r['provenance'] for r in data['challenge']}):
        suites[provenance] = [r for r in data['challenge'] if r['provenance']==provenance]
    reports = {}
    for name, rows in suites.items():
        report, scored = evaluate_rows(model, tokenizer, rows, config, root, tag+'_'+name)
        if name == 'authored_instruction_pairs':
            report['paired_instruction_diagnostics'] = {
                label: {str(row['variant']): {k: score[k] for k in ('tp', 'fp', 'fn', 'message_has_leak', 'exact_match')}
                        for row, score in zip(rows, scored) if row['pair']==label}
                for label in ('SIN', 'EMAIL', 'DRIVER_LICENSE')}
            write_json(root/(tag+'_'+name+'_report.json'), report)
        reports[name] = report
        print(name, json.dumps({'f1': report['entity_micro']['f1'],
              'recall': report['entity_micro']['recall'],
              'PII_message_leak': report['pii_message_leak_rate'],
              'clean_false_alarm': report['clean_message_false_alarm_rate']}))
    write_json(root/(tag+'_report.json'), reports)
    with (root/(tag+'_per_entity.csv')).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['suite', 'label', 'precision', 'recall', 'f1',
                                               'support', 'tp', 'fp', 'fn', 'redaction_misses', 'redaction_miss_rate'])
        writer.writeheader()
        for suite, report in reports.items():
            for label, values in report['per_entity'].items():
                writer.writerow({'suite': suite, 'label': label, **values})
    return reports


def cpu_benchmark(model, tokenizer, data, config, root, repeats=3):
    """FP32 CPU benchmark after moving the same checkpoint; no GPU inference."""
    import platform
    import torch
    model.to('cpu').float().eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    threads = min(2, os.cpu_count() or 1)
    torch.set_num_threads(threads)
    cases = {'short_email': next(r for r in data['challenge'] if r['id']=='ettin-behavior:repeat-email'),
             '5kb_with_pii': next(r for r in data['challenge'] if r['id']=='ettin-long:1:end'),
             '5kb_clean': next(r for r in data['challenge'] if r['id']=='ettin-long:0:start')}
    result = {'device': 'cpu', 'dtype': 'float32', 'threads': threads, 'platform': platform.platform(),
              'processor': platform.processor(), 'cases': {},
              'scope': 'Warm model; tokenization, all chunks, forward pass and decoding. Excludes loading, network, Gradio queues. Colab CPU is not the old laptop CPU.'}
    for name, row in cases.items():
        warmup = predict(model, tokenizer, row, config)
        timings, scored, failures = [], [], 0
        for _ in range(repeats):
            p = predict(model, tokenizer, row, config)
            timings.append(p['latency_s'])
            scored.append(score_spans(row, p))
            failures += not p['valid']
        from pii_core import percentile
        result['cases'][name] = {'bytes': len(row['text'].encode('utf-8')), 'repeats': repeats,
            'median_s': percentile(timings, .5), 'p95_s': percentile(timings, .95),
            'failures': failures, 'warmup_valid': warmup['valid'],
            'behavior': span_report(scored)}
        write_json(root/'cpu_latency.json', result)
    return result


def export_summary(root, destination):
    """Explicit aggregate-only allowlist; model/data/checkpoints stay private."""
    import zipfile
    names = ['manifest.json', 'data_audit.json', 'training_complete.json', 'training_history.json',
             'latest_dev_report.json', 'regex_report.json', 'regex_per_entity.csv',
             'gpu_report.json', 'gpu_per_entity.csv', 'cpu_report.json', 'cpu_per_entity.csv',
             'cpu_latency.json']
    present = [name for name in names if (root/name).exists()]
    required = {'manifest.json', 'data_audit.json', 'training_complete.json', 'gpu_report.json',
                'gpu_per_entity.csv', 'regex_report.json', 'regex_per_entity.csv'}
    missing = sorted(required-set(present))
    if missing:
        raise RuntimeError('Incomplete run; missing required summaries: '+', '.join(missing))
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in present:
            archive.write(root/name, arcname=name)
    print('Aggregate summary:', destination)
    return str(destination)
