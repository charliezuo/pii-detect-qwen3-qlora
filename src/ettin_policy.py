"""Deployment-only copy of the approved SIN policy; generated, do not edit.
Parity with the frozen calibration implementation is checked offline.
"""
import re
from pii_core import Span, span_dict, spans_of, validate_spans

POLICY_SOURCE_SHA256 = '06cae8cd1a5695d5914882f8fcf173ecb13fc5ba60295011042f643e26630284'

def sin_format(value):
    if re.fullmatch(r'\d{9}', value):
        return 'compact'
    if re.fullmatch(r'\d{3} \d{3} \d{3}', value):
        return 'spaces'
    if re.fullmatch(r'\d{3}-\d{3}-\d{3}', value):
        return 'hyphens'
    return 'other'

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
