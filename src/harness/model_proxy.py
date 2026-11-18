"""Loopback Responses proxy: account for each real Codex provider request."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from contextlib import contextmanager
import json
from pathlib import Path
import threading,time
import urllib.request
import urllib.error
from runtime.request_budget import RequestReservation,ledger,BudgetExceeded


class ModelProxy:
    def __init__(self,output,config,*,max_requests=None,max_tokens=None):
        self.output=output;self.config=config;self.max_requests=max_requests;self.max_tokens=max_tokens
        self.lock=threading.Lock();self.requests=0;self.tokens=0;self.handoff=False
        self.usage_seen={}
        self.budget_stop_reason=None
        self.upstream_http_status=None
        self.upstream_error_code=None;self.retry_after_seconds=None
        # A slow local MCP tool may yield through the CLI's code-mode wrapper.
        # Do not pay for repeated model polls while the host already knows that
        # no new evidence is ready. This does not skip any tool result.
        self.tool_idle=threading.Event();self.tool_idle.set()
        parent=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                if self.path!='/v1/responses':self.send_error(404);return
                if parent.handoff:
                    # A validated tool action already crossed the boundary.
                    # A paid natural-language acknowledgement adds no evidence.
                    self.send_response(409);self.send_header('Content-Type','application/json');self.end_headers()
                    self.wfile.write(b'{"error":{"message":"Executor handoff; await the next measured state","type":"harness_handoff"}}')
                    self.close_connection=True;return
                sent=False;body={}
                try:
                    body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    if body.get('model')!=parent.config.model:raise ValueError('Unexpected model')
                    parent.wait_for_tool()
                    if parent.handoff:
                        self.send_response(409);self.send_header('Content-Type','application/json');self.end_headers()
                        self.wfile.write(b'{"error":{"message":"Executor handoff","type":"harness_handoff"}}')
                        return
                    # Preserve the caller/provider response limit. The explicit
                    # budget policy is the only local place allowed to cap it;
                    # the user disabled those token quotas for the main model.
                    body['store']=False
                    with parent.reserve(body) as reservation:
                        request=urllib.request.Request(parent.config.base_url.rstrip('/')+'/responses',
                            data=json.dumps(body).encode(),headers={'Authorization':'Bearer '+parent.config.api_key,
                            'Content-Type':'application/json','User-Agent':'active-reconstruction-harness/1'})
                        with urllib.request.urlopen(request,timeout=180) as response:
                            self.send_response(200);self.send_header('Content-Type',response.headers.get('Content-Type','application/json'))
                            self.send_header('Connection','close');self.end_headers();sent=True
                            if body.get('stream'):
                                for line in response:
                                    if line.startswith(b'data: '):
                                        try:
                                            event=json.loads(line[6:])
                                            if event.get('type') in ('response.completed','response.incomplete'):
                                                parent.record_usage(reservation,event['response'])
                                        except (ValueError,KeyError):pass
                                    self.wfile.write(line);self.wfile.flush()
                            else:
                                data=response.read();parent.record_usage(reservation,json.loads(data));self.wfile.write(data)
                except Exception as exc:
                    if isinstance(exc,BudgetExceeded):parent.budget_stop_reason=str(exc)
                    upstream_status=getattr(exc,'code',None)
                    if isinstance(upstream_status,int):parent.upstream_http_status=upstream_status
                    if isinstance(exc,urllib.error.HTTPError):
                        parent.upstream_error_code=None;parent.retry_after_seconds=None
                        try:
                            payload=json.loads(exc.read(65536));code=payload.get('error',{}).get('code')
                            if code in ('insufficient_quota','billing_hard_limit_reached','rate_limit_exceeded'):
                                parent.upstream_error_code=code
                        except (ValueError,AttributeError,TypeError):pass
                        try:
                            retry_after=float(exc.headers.get('Retry-After','5'))
                            parent.retry_after_seconds=retry_after if 0<=retry_after<=30 else None
                        except (ValueError,TypeError,AttributeError):pass
                    with (Path(parent.output)/'harness_transport_errors.jsonl').open('a') as stream:
                        stream.write(json.dumps({'error_type':type(exc).__name__,
                            'content_encoding':self.headers.get('Content-Encoding'),
                            'transfer_encoding':self.headers.get('Transfer-Encoding'),
                            'content_length':self.headers.get('Content-Length'),
                            'received_model':body.get('model'),'expected_model':parent.config.model,
                            'http_status':getattr(exc,'code',None),
                            'provider_error_code':getattr(parent,'upstream_error_code',None)})+'\n')
                    if not sent:
                        status=429 if isinstance(exc,BudgetExceeded) else upstream_status if isinstance(upstream_status,int) else 502
                        self.send_response(status)
                        self.send_header('Content-Type','application/json');self.end_headers()
                        self.wfile.write(json.dumps({'error':{'message':type(exc).__name__,
                            'type':'upstream_http_'+str(upstream_status) if isinstance(upstream_status,int) else 'harness_transport'}}).encode())
                finally:self.close_connection=True
        self.server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.url='http://127.0.0.1:'+str(self.server.server_port)+'/v1'

    @contextmanager
    def local_tool(self):
        self.tool_idle.clear()
        try:yield
        finally:self.tool_idle.set()

    def wait_for_tool(self):
        started=time.monotonic()
        while not self.tool_idle.wait(.25):
            if time.monotonic()-started>1100:raise TimeoutError('Local tool did not complete')
        waited=time.monotonic()-started
        if waited>.1:
            with (Path(self.output)/'harness_local_waits.jsonl').open('a') as stream:
                stream.write(json.dumps({'wait_seconds':waited,'provider_called_during_wait':False})+'\n')

    @contextmanager
    def reserve(self,body):
        # The provider can complete a response without closing its SSE stream.
        # Include that usage before authorizing another request, without double
        # counting it when RequestReservation finally commits to the ledger.
        with self.lock:
            prefix=str(Path(self.output).resolve())
            with ledger(self.output) as state:
                rows=[(i,r) for i,r in enumerate(state['requests'])
                      if r['scope_output']==prefix or r['scope_output'].startswith(prefix+'/')]
                episode_limits_disabled=state.get('model_policies',{}).get(body.get('model'),{}).get('episode_limits')=='disabled_by_user'
            self.tokens=sum(max(r.get('reported_tokens') or 0,self.usage_seen.get(i,0)) for i,r in rows)
            if not episode_limits_disabled and ((self.max_requests is not None and len(rows)>=self.max_requests)
                    or (self.max_tokens is not None and self.tokens>=self.max_tokens)):
                raise BudgetExceeded('Episode request/token threshold reached')
            reservation=RequestReservation(self.output,'codex_harness',body)
            reservation.__enter__()
            self.requests+=1
        try:
            yield reservation
        except BaseException as exc:
            reservation.__exit__(type(exc),exc,exc.__traceback__)
            raise
        else:
            reservation.__exit__(None,None,None)

    def record_usage(self,reservation,response):
        reservation.record(response)
        usage=reservation.usage or {};total=usage.get('total_tokens')
        if total is None and type(usage.get('input_tokens')) is int and type(usage.get('output_tokens')) is int:
            total=usage['input_tokens']+usage['output_tokens']
        if type(total) is int and total>=0:
            with self.lock:self.usage_seen[reservation.index]=max(total,self.usage_seen.get(reservation.index,0))

    def close(self):
        self.server.shutdown();self.server.server_close();self.thread.join(timeout=3)
