"""Shared, process-safe limits for paid Python requests; never store payloads/keys.

Attempts are a hard pre-send limit, including retries. Token usage is reported
after a response: concurrent/in-flight requests can overshoot that threshold.
An interrupted attempt remains charged; unknown usage is never treated as free.
Past comparable requests provide a conservative pre-send forecast, not an
exact tokenizer or a provider-enforced monetary ceiling.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import urllib.request


class BudgetExceeded(RuntimeError):
    pass


def pregrasp_request_floor(cached_phases=(),identity_cache=False,numeric_model=False):
    """Known mandatory first-pass calls before grasp, excluding retries.

    A cache may miss, so this is a lower bound, never a completion guarantee.
    Count localization and segmentation review as well as policy decisions.
    """
    phases={'bootstrap','park_observer','grasp'}-set(cached_phases)
    return 1+len(phases)+(0 if identity_cache else 3)+(0 if numeric_model else 2)


def budget_path(output):
    if os.getenv('AGENT_BUDGET_FILE'):return Path(os.environ['AGENT_BUDGET_FILE'])
    project_outputs=(Path(__file__).resolve().parents[2]/'outputs').resolve()
    # A benchmark under experiments/ must not silently receive a fresh budget.
    if Path(output).resolve().is_relative_to(project_outputs.parent):
        return project_outputs/'_control/api_budget.json'
    return Path(output)/'api_budget.json'


def limits():
    defaults = dict(attempts=40, reported_tokens=500000, images=48, text_chars=160000,
                    output_tokens=8192, unknown_responses=3)
    result={k:int(os.getenv('AGENT_BUDGET_'+k.upper(),v)) for k,v in defaults.items()}
    if any(v<=0 for v in result.values()):raise ValueError('Budget limits must be positive')
    return result


def payload_size(value):
    """Structural bounds, not an estimate of provider vision-token charges."""
    images=chars=0
    def visit(x):
        nonlocal images,chars
        if isinstance(x,dict):
            if x.get('type') in ('input_image','image_url'):
                images+=1;return
            for key,v in x.items():
                if key not in ('image_url','encrypted_content'):visit(v)
        elif isinstance(x,list):
            for v in x:visit(v)
        elif isinstance(x,str):chars+=len(x)
    visit(value);return images,chars


@contextmanager
def ledger(output):
    path=budget_path(output);path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state=json.loads(path.read_text()) if path.exists() else {
            'limits':limits(),'attempts':0,'reported_tokens':0,'unknown_responses':0,'requests':[],
            'scope':'Hard pre-send attempt/context limits; reported-token threshold checked before next send, not a currency ceiling. In-flight overshoot and unknown usage remain explicit.'}
        try:yield state
        finally:
            temporary=path.with_suffix('.tmp')
            temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(path)


def budget_view(state, model=None):
    """Exact-model policies apply prospectively; legacy charges stay shared.

    Keep the all-model audit totals intact. A new isolated policy cannot refund
    historical spending or consume another model's remaining allowance.
    Missing/unknown model IDs always use the conservative shared policy.
    """
    policy=state.get('model_policies',{}).get(model)
    scope=('model:'+model) if policy is not None else 'shared'
    lim={**state['limits'],**(policy or {})}
    rows=[r for r in state['requests'] if r.get('budget_scope','shared')==scope]
    def usage(entries):
        return {'attempts':len(entries),
            'reported_tokens':sum(r.get('reported_tokens') or 0 for r in entries),
            'unknown_responses':sum(r['status']!='in_flight' and r.get('reported_tokens') is None for r in entries)}
    if scope=='shared':
        excluded=usage([r for r in state['requests'] if r.get('budget_scope','shared')!='shared'])
        used={k:state[k]-excluded[k] for k in excluded}
    else:used=usage(rows)
    return scope,lim,used,rows


def episode_limit_reason(state, output, model=None):
    """Apply a declared per-run threshold to every role, including CaP/perception."""
    if state.get('model_policies',{}).get(model,{}).get('episode_limits')=='disabled_by_user':return None
    root=os.getenv('AGENT_EPISODE_ROOT')
    if not root or not Path(output).resolve().is_relative_to(Path(root).resolve()):return None
    rows=[r for r in state['requests'] if r.get('scope_output') and
          Path(r['scope_output']).resolve().is_relative_to(Path(root).resolve())]
    requests=int(os.getenv('HARNESS_MAX_REQUESTS','0'))
    tokens=int(os.getenv('HARNESS_MAX_TOKENS','0'))
    if requests and len(rows)>=requests:return 'episode_requests_limit'
    if tokens and sum(r.get('reported_tokens') or 0 for r in rows)>=tokens:return 'episode_reported_tokens_limit'
    return None


def check_available(output, model=None):
    """Fail before expensive local planning if another API call is impossible.

    No reservation or send; RequestReservation still performs the authoritative
    payload/forecast checks immediately before the actual request.
    """
    if os.getenv('AGENT_OFFLINE_ONLY','0')=='1':raise BudgetExceeded('Paid request blocked: offline_reconstruction_mode')
    with ledger(output) as state:
        reason=episode_limit_reason(state,output,model)
        if reason:raise BudgetExceeded('Paid request blocked: '+reason)
        _,lim,used,_=budget_view(state,model)
        for field in ('attempts','reported_tokens','unknown_responses'):
            if lim[field] is not None and used[field]>=lim[field]:raise BudgetExceeded('Paid request blocked: '+field)


class RequestReservation:
    def __init__(self,output,role,body):
        self.output=output;self.role=role;self.body=body;self.usage=None;self.received=False
    def __enter__(self):
        if os.getenv('AGENT_OFFLINE_ONLY','0')=='1':
            raise BudgetExceeded('Paid request blocked: offline_reconstruction_mode')
        images,chars=payload_size(self.body)
        with ledger(self.output) as state:
            model=self.body.get('model')
            scope,lim,used,rows=budget_view(state,model);reason=episode_limit_reason(state,self.output,model)
            forecast=0
            for row in state['requests']:
                total=row.get('reported_tokens')
                if (row['role']!=self.role or row.get('model') not in (None,model)
                        or type(total) is not int or total<=0):continue
                # Do not assume smaller images/text mean proportionally cheaper
                # reasoning. Growth is charged conservatively; shrinkage awaits
                # measured usage. Legacy ledgers remain readable.
                ratio=max(1,images/max(row.get('images',0),1),chars/max(row.get('text_chars',0),1))
                forecast=max(forecast,math.ceil(total*ratio))
            reserved=sum(r.get('forecast_tokens',0) for r in rows if r['status']=='in_flight')
            for field in ('attempts','reported_tokens','unknown_responses'):
                value=used[field]
                if field=='unknown_responses':value+=sum(r['status']=='in_flight' for r in rows)
                if lim[field] is not None and value>=lim[field]:reason=field+'_limit';break
            if reason is None and lim['reported_tokens'] is not None and forecast and used['reported_tokens']+reserved+forecast>lim['reported_tokens']:
                reason='forecast_token_limit'
                state['last_forecast']={'budget_scope':scope,'reported_tokens':used['reported_tokens'],
                    'in_flight_forecast_tokens':reserved,'request_forecast_tokens':forecast,
                    'scope':'History-based pre-send estimate; actual provider usage can differ.'}
            if images>lim['images']:reason='request_image_limit'
            if chars>lim['text_chars']:reason='request_text_limit'
            if reason:
                state['last_stop_reason']=reason
                raise BudgetExceeded('Paid request blocked: '+reason)
            field=('max_completion_tokens' if 'max_completion_tokens' in self.body else 'max_tokens') if 'messages' in self.body else 'max_output_tokens'
            if lim['output_tokens'] is not None:
                self.body[field]=min(int(self.body.get(field,lim['output_tokens'])),lim['output_tokens'])
            self.index=len(state['requests']);state['attempts']+=1
            state['requests'].append({'role':self.role,'status':'in_flight','images':images,
                'model':model,'budget_scope':scope,'forecast_tokens':forecast,
                'scope_output':str(Path(self.output).resolve()),
                'text_chars':chars,'started_at_utc':datetime.now(timezone.utc).isoformat()})
        return self
    def record(self,response):
        self.received=True
        if hasattr(response,'model_dump'):response=response.model_dump()
        self.usage=response.get('usage') if isinstance(response,dict) else None
    def __exit__(self,kind,error,tb):
        usage=self.usage or {};total=usage.get('total_tokens')
        if total is None and 'input_tokens' in usage and 'output_tokens' in usage:
            total=usage['input_tokens']+usage['output_tokens']
        valid=type(total) is int and total>=0
        with ledger(self.output) as state:
            row=state['requests'][self.index]
            row.update(status='received' if self.received else 'failed_or_interrupted',
                       reported_tokens=total if valid else None,error_type=kind.__name__ if kind else None)
            # Keep provider usage, including cache hits, for cost attribution.
            # A reported total is not the number of newly generated tokens.
            if usage:row['usage']=usage
            if error is not None and (isinstance(error,urllib.error.HTTPError) or getattr(error,'status_code',None) is not None):
                from runtime.response_protocol import http_error_diagnostic
                row['diagnostic']=http_error_diagnostic(error)
            if valid:state['reported_tokens']+=total
            else:state['unknown_responses']+=1


def request_json(output,role,url,body,headers,timeout):
    with RequestReservation(output,role,body) as reservation:
        request=urllib.request.Request(url,data=json.dumps(body).encode(),headers=headers,method='POST')
        with urllib.request.urlopen(request,timeout=timeout) as response:payload=json.load(response)
        reservation.record(payload)
        return payload


def external_reserve(output, role, body):
    """Reserve an external transport in the same locked ledger as Python.

    No headers or credentials cross this bridge. A killed transport leaves an
    in-flight entry, so its usage is never silently refunded.
    """
    reservation=RequestReservation(output,role,body)
    reservation.__enter__()
    return {'index':reservation.index,'body':body,'ledger':str(budget_path(output).resolve())}


def external_complete(output, index, *, received=False, usage=None):
    with ledger(output) as state:
        if type(index) is not int or not 0<=index<len(state['requests']):
            raise ValueError('Invalid external reservation')
        row=state['requests'][index]
        if row['scope_output']!=str(Path(output).resolve()) or row['status']!='in_flight':
            raise ValueError('External reservation is stale or belongs to a different output')
        usage=usage or {};total=usage.get('total_tokens')
        if total is None and 'input_tokens' in usage and 'output_tokens' in usage:
            total=usage['input_tokens']+usage['output_tokens']
        valid=type(total) is int and total>=0
        row.update(status='received' if received else 'failed_or_interrupted',
                   reported_tokens=total if valid else None,
                   error_type=None if received else 'ExternalTransportFailure')
        if valid:state['reported_tokens']+=total
        else:state['unknown_responses']+=1
    return {'recorded':True}


if __name__=='__main__':
    import argparse,sys
    parser=argparse.ArgumentParser(description='Local budget bridge; never sends a model request.')
    parser.add_argument('operation',choices=('reserve','complete'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:
        value=json.load(sys.stdin)
        result=(external_reserve(args.output,'procedura',value) if args.operation=='reserve'
                else external_complete(args.output,**value))
        print(json.dumps({'ok':True,**result}))
    except BudgetExceeded as exc:
        print(json.dumps({'ok':False,'reason':str(exc)}));sys.exit(3)
    except Exception as exc:
        print(json.dumps({'ok':False,'reason':type(exc).__name__}));sys.exit(2)
