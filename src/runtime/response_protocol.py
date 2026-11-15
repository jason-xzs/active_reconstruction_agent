"""Normalize Responses envelopes, including this gateway's wrapped failure SSE.

No provider message, credentials or reasoning text is copied into diagnostics.
Only terminal responses can reach model-output validators.
"""
import json
import math
import re
import time
import urllib.error
import os
import itertools

QUOTA_PHRASES=('insufficient_quota','quota exceeded','exceeded your current quota','exceeded your quota',
               '额度已用尽','配额已用尽','余额不足','insufficient balance','insufficient credit')


def service_attempts():
    """Zero means keep waiting for transient service faults, until stopped."""
    count = int(os.getenv('AGENT_SERVICE_RETRY_ATTEMPTS', '0'))
    if count < 0:
        raise ValueError('AGENT_SERVICE_RETRY_ATTEMPTS must be nonnegative')
    return itertools.count() if count == 0 else iter(range(count))


def service_retry_exhausted(attempt):
    count = int(os.getenv('AGENT_SERVICE_RETRY_ATTEMPTS', '0'))
    return count > 0 and attempt + 1 >= count


def persistent_service_wait():
    return os.getenv('AGENT_SERVICE_RETRY_ATTEMPTS', '0') == '0'


def http_error_diagnostic(error):
    """Read an HTTP error once, retaining only safe classifications.

    Some gateways use rate_limit_exceeded for an exhausted account quota.
    Retrying that response forever cannot restore credit. Cache classifications
    so the outer audit still sees them after the response stream was consumed.
    """
    cached=getattr(error,'_ara_http_diagnostic',None)
    if cached is not None:return dict(cached)
    status=error.code if isinstance(error,urllib.error.HTTPError) else getattr(error,'status_code',None)
    result={'http_status':status}
    try:
        if isinstance(error,urllib.error.HTTPError):body=error.read(16384).decode('utf-8',errors='replace').lower()
        else:
            data=getattr(error,'body',{}) or {}
            body=json.dumps(data,ensure_ascii=False).lower()
            details=data.get('error',data) if isinstance(data,dict) else {}
            for key in ('code','param'):
                value=details.get(key)
                if isinstance(value,str) and re.fullmatch(r'[A-Za-z0-9_.\[\]]{1,160}',value):result['error_'+key]=value
        for label,phrases in {
            'invalid_key':('invalid_api_key','invalid api key','invalid token'),
            'model_access':('model_not_found','model_not_allowed','model access','模型权限','无权访问','模型不可用','无可用渠道'),
            'permission':('permission','forbidden','not allowed','access denied'),
            'quota':QUOTA_PHRASES,
            'unsupported_endpoint':('unsupported endpoint','not found','method not allowed'),
            'html_response':('<!doctype html','<html'),
        }.items():
            if any(phrase in body for phrase in phrases):result[label]=True
    except (OSError,ValueError,TypeError):pass
    error._ara_http_diagnostic=result
    return dict(result)


def sdk_stream_service_error(error):
    """Recover typed error fields hidden by the SDK's generic SSE APIError.

    OpenAI's low-level stream raises before yielding an event with `error`.
    Never copy its message, headers, request, or credential-bearing repr.
    Unknown/authorization failures remain non-retryable.
    """
    body=getattr(error,'body',None)
    if type(error).__name__!='APIError' or not isinstance(body,dict):return None
    details=body.get('error',body)
    return ResponseServiceError(details) if isinstance(details,dict) else None


def is_transient_service_error(error):
    if isinstance(error, ResponseServiceError):
        return error.retryable
    status = error.code if isinstance(error, urllib.error.HTTPError) else getattr(error, 'status_code', None)
    if status is not None:
        if status==429 and http_error_diagnostic(error).get('quota'):return False
        # Reverse proxies can fail before an upstream response exists. These
        # are transport faults, not invalid modeling decisions. Do not include
        # persistent TLS/configuration errors (525/526) or authorization errors.
        return status in (408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524)
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError)) or type(error).__name__ in ('APIConnectionError', 'APITimeoutError', 'RemoteDisconnected')


class ResponseServiceError(ValueError):
    def __init__(self, error, status='failed'):
        def label(value):
            return value if isinstance(value,str) and re.fullmatch(r'[a-zA-Z0-9_]{1,80}',value) else 'unspecified'
        self.code=label(error.get('code'))
        self.error_type=label(error.get('type'))
        self.response_status=label(status)
        self.retryable=self.code in ('server_is_overloaded','server_error','rate_limit_exceeded','incomplete_response_stream') or self.error_type in ('service_unavailable_error','server_error','rate_limit_error')
        self.quota=any(phrase in json.dumps(error,ensure_ascii=False).lower() for phrase in QUOTA_PHRASES)
        if self.quota:self.retryable=False
        self.retry_after_s=None
        headers=error.get('headers') or {}
        try:
            delay=float(headers['retry-after-ms'])/1000 if 'retry-after-ms' in headers else float(headers['retry-after'])
            if math.isfinite(delay) and delay>=0:self.retry_after_s=delay
        except (KeyError,ValueError,TypeError):pass
        super().__init__('Responses service failure: '+self.code)

    def diagnostic(self):
        return {'response_status':self.response_status,'service_error_code':self.code,
                'service_error_type':self.error_type,'retry_after_s':self.retry_after_s,'quota':self.quota}


def normalize_response(payload):
    if not isinstance(payload,dict):raise ValueError('Responses payload must be an object')
    wrapped=payload.get('output_text')
    if not isinstance(payload.get('output'),list) and isinstance(wrapped,str) and wrapped.lstrip().startswith(('event:','data:')):
        terminal=None
        for frame in wrapped.replace('\r\n','\n').split('\n\n'):
            data='\n'.join(line[5:].lstrip() for line in frame.split('\n') if line.startswith('data:'))
            if not data or data=='[DONE]':continue
            try:event=json.loads(data)
            except json.JSONDecodeError as error:
                raise ResponseServiceError({'code':'incomplete_response_stream','type':'transport_error'}) from error
            if event.get('type') in ('response.completed','response.failed','response.incomplete'):
                terminal=event.get('response')
        if not isinstance(terminal,dict):
            raise ResponseServiceError({'code':'incomplete_response_stream','type':'transport_error'})
        payload=terminal
    if payload.get('error') or payload.get('status') in ('failed','incomplete','cancelled'):
        raise ResponseServiceError(payload.get('error') or {},payload.get('status','failed'))
    if payload.get('status') not in (None,'completed'):
        raise ValueError('Responses result is not complete')
    if not isinstance(payload.get('output'),list):raise ValueError('Responses result has no output array')
    return payload


def wait_for_service_retry(error, attempt):
    backoff=min(300,5*2**min(attempt,6))
    delay=error.retry_after_s if isinstance(error,ResponseServiceError) and error.retry_after_s is not None else backoff
    headers=getattr(error,'headers',None) or getattr(getattr(error,'response',None),'headers',None)
    if headers:
        try:
            advertised=float(headers.get('retry-after-ms'))/1000 if headers.get('retry-after-ms') else float(headers.get('retry-after') or headers.get('Retry-After'))
            if math.isfinite(advertised) and advertised>=0:delay=advertised
        except (ValueError,TypeError):pass
    # Respect long Retry-After values and avoid hammering an overloaded gateway.
    delay=max(delay,backoff)
    print(f'[api] transient service failure; waiting {delay:.1f}s before retry; physics stays paused',flush=True)
    deadline=time.monotonic()+delay
    while True:
        remaining=deadline-time.monotonic()
        if remaining<=0:break
        time.sleep(min(remaining,30))
