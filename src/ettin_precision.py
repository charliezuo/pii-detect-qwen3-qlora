"""Conservative SIN assembly, explicit-negative handling and leakage-aware selection.

Malformed predictions are retained for review unless they lie wholly within an
explicitly named out-of-scope reference. No checksum filter or global shape drop.
"""
from collections import Counter
import re

from pii_core import LABELS, Span, span_dict, spans_of, validate_spans
from ettin_core import score_spans
from ettin_v2_fixtures import sin_format
from ettin_v2_runtime import report_for

POLICIES=('raw','assemble','negative_context','assemble_negative_context')
NINE=re.compile(r'(?<![A-Za-z0-9])(?:\d{9}|\d{3} \d{3} \d{3}|\d{3}-\d{3}-\d{3})(?![A-Za-z0-9])')
POSITIVE=re.compile(r'(?i)\b(?:SIN|S\.I\.N\.|social[ -]insurance(?:\s+(?:number|no\.?))?)')
NEGATIVE=re.compile(
    r'(?i)\b(?:order|invoice|purchase|parcel|tracking|inventory|product|serial|receipt|passport|'
    r'US\s+(?:SSN|social security(?: number)?)|UK\s+(?:NI|national insurance(?: number)?))'
    r'(?:\s+(?:number|reference|code|identifier|tag|serial|is|contains|no\.?))*\s*[:=#-]?\s*'
    r'(?P<value>(?:[A-Z]{1,4}[ -]?)?\d(?:[ -]?\d){2,15}(?:[ -]?[A-Z])?)(?![A-Za-z0-9])')


def positive_context(text,start,end):
    prefix=text[max(0,start-100):start]
    for match in POSITIVE.finditer(prefix):
        gap=prefix[match.end():]
        if re.fullmatch(r'(?i)[\s:=#-]*(?:(?:value|is|number|no\.?)[\s:=#-]*)?',gap):
            return True
    suffix=text[end:end+100]
    return bool(re.match(r'(?i)\s*(?:is|was)\s+(?:my\s+|the\s+)?(?:Canadian\s+)?'
                         r'(?:SIN\b|social[ -]insurance(?: number)?)',suffix))


def apply_policy(row,prediction,policy):
    if policy not in POLICIES:
        raise ValueError('Unknown precision policy')
    result={**prediction}
    if not prediction.get('valid',True):
        return {**result,'needs_review':True,'policy_actions':['inference_failed']}
    text=row['text']
    try:
        raw=validate_spans(text,spans_of(prediction))
    except (ValueError,KeyError,TypeError):
        return {**result,'spans':[],'valid':False,'error':'invalid_native_spans',
                'needs_review':True,'policy_actions':['invalid_native_spans']}
    others=[s for s in raw if s.label!='SIN']
    sins=[s for s in raw if s.label=='SIN']
    actions=[]
    if 'negative_context' in policy:
        negative=[m.span('value') for m in NEGATIVE.finditer(text)]
        retained=[]
        for span in sins:
            explicit=next(((a,b) for a,b in negative if a<=span.start<span.end<=b),None)
            if explicit and not positive_context(text,*explicit):
                actions.append('suppressed_explicit_non_sin_reference')
            else:
                retained.append(span)
        sins=retained
    if 'assemble' in policy:
        candidates=[Span(m.start(),m.end(),'SIN') for m in NINE.finditer(text)
                    if positive_context(text,m.start(),m.end())]
        assembled=[]
        for span in sins:
            target=next((c for c in candidates if c.start<=span.start<span.end<=c.end
                         and not any(c.start<o.end and o.start<c.end for o in others)
                         and all(not (c.start<s.end and s.start<c.end)
                                 or c.start<=s.start<s.end<=c.end for s in sins)),None)
            if target and target!=span:
                assembled.append(target)
                actions.append('completed_sin_from_existing_fragment')
            else:
                assembled.append(span)
        sins=assembled
    spans=validate_spans(text,others+sins)
    unresolved=sum(sin_format(text[s.start:s.end])=='other' for s in spans if s.label=='SIN')
    return {**result,'spans':[span_dict(s) for s in spans],
            'needs_review':bool(unresolved),'policy_actions':actions,
            'unresolved_sin_predictions':unresolved,'policy':policy}


def assess(rows,predictions,policy='raw'):
    if len(rows)!=len(predictions):
        raise ValueError('Incomplete prediction list')
    processed,scored=[],[]
    for row,prediction in zip(rows,predictions):
        if prediction.get('id',row['id'])!=row['id']:
            raise ValueError('Prediction IDs/order differ from frozen messages')
        p=apply_policy(row,prediction,policy)
        processed.append(p)
        scored.append(score_spans(row,p))
    report=report_for(rows,scored)
    report['policy']=policy
    report['review_rate_with_policy']=sum(p['needs_review'] for p in processed)/len(rows)
    report['policy_action_counts']=dict(Counter(a for p in processed for a in p['policy_actions']))
    report['by_source']={}
    for source in sorted({r['provenance'] for r in rows}):
        subset=[(r,s,p) for r,s,p in zip(rows,scored,processed) if r['provenance']==source]
        child=report_for([r for r,_,_ in subset],[s for _,s,_ in subset])
        child['review_rate_with_policy']=sum(p['needs_review'] for _,_,p in subset)/len(subset)
        report['by_source'][source]=child
    return report,scored,processed


def guards(baseline,candidate,per_message=False,baseline_scored=None,candidate_scored=None):
    """Require no supported-label TP loss, no extra leakage or false alarms per source."""
    reasons=[]
    for source,b in baseline['by_source'].items():
        c=candidate['by_source'][source]
        for label in LABELS:
            if c['per_entity'][label]['tp'] < b['per_entity'][label]['tp']:
                reasons.append(source+':'+label+':tp_loss')
        for key in ('leaked_chars','missed_entities_after_redaction','unnecessary_redacted_chars'):
            if c['totals'][key]>b['totals'][key]:
                reasons.append(source+':'+key+'_increase')
        for key in ('pii_message_leak_rate','clean_message_false_alarm_rate'):
            if b[key] is not None and (c[key] is None or c[key]>b[key]+1e-12):
                reasons.append(source+':'+key+'_increase')
        if c['prediction_valid_rate'] < b['prediction_valid_rate']:
            reasons.append(source+':inference_failure_increase')
        if source!='synthetic_canadian_v2' and c['totals']['fp']>b['totals']['fp']:
            reasons.append(source+':false_positive_increase')
    if per_message:
        if baseline_scored is None or candidate_scored is None or len(baseline_scored)!=len(candidate_scored):
            raise ValueError('Per-message guard requires paired scored rows')
        for b,c in zip(baseline_scored,candidate_scored):
            if b['id']!=c['id']:
                raise ValueError('Paired guard IDs differ')
            if c['leaked_chars']>b['leaked_chars']:
                reasons.append('per_message:leak_increase')
            if c['unnecessary_redacted_chars']>b['unnecessary_redacted_chars']:
                reasons.append('per_message:unnecessary_redaction_increase')
            if any(c['by_label'][label]['tp']<b['by_label'][label]['tp'] for label in LABELS):
                reasons.append('per_message:tp_loss')
    return {'passed':not reasons,'reasons':dict(Counter(reasons)),
            'scope':'Observed development data only; not a guarantee on unseen messages.'}


def precision_key(report):
    short=report['by_source']['synthetic_canadian_v2']
    return (short['entity_micro']['precision'] or 0,short['per_entity']['SIN']['precision'] or 0,
            -(short['clean_message_false_alarm_rate'] or 0),report['entity_micro']['f1'] or 0)


def calibrate(rows,predictions):
    baseline,base_scored,_=assess(rows,predictions,'raw')
    trials,chosen={},'raw'
    for policy in POLICIES:
        report,scored,_=assess(rows,predictions,policy)
        guard=guards(baseline,report,True,base_scored,scored)
        trials[policy]={'report':report,'guard':guard}
        if guard['passed'] and precision_key(report)>precision_key(trials[chosen]['report']):
            chosen=policy
    return {'selected_policy':chosen,'selection_basis':'Development Canadian-short precision, SIN precision, false alarms; recall/leakage guards.',
            'trials':trials}


def error_audit(rows,predictions):
    _,scored,processed=assess(rows,predictions,'raw')
    false_shapes,overlap_types,families=Counter(),Counter(),Counter()
    for row,s,p in zip(rows,scored,processed):
        gold={g for g in spans_of(row) if g.label=='SIN'}
        other_gold=[g for g in spans_of(row) if g.label!='SIN']
        for pred in spans_of({'spans':p.get('spans',[]) if p.get('valid',True) else []}):
            if pred.label!='SIN' or pred in gold:
                continue
            value=row['text'][pred.start:pred.end]
            digits=sum(c.isdigit() for c in value)
            shape=sin_format(value)
            false_shapes[f'{shape}:digits={digits}:letters={any(c.isalpha() for c in value)}']+=1
            overlap_types['overlaps_other_pii' if any(pred.start<g.end and g.start<pred.end for g in other_gold)
                          else 'overlaps_gold_sin' if any(pred.start<g.end and g.start<pred.end for g in gold)
                          else 'outside_gold_pii']+=1
            families[row.get('group','unknown')]+=1
    return {'false_sin_shapes':dict(false_shapes),'false_sin_overlap_categories':dict(overlap_types),
            'false_sin_by_template_group':dict(families),
            'note':'Aggregate diagnostics only. Source text and predicted strings are kept private.'}
