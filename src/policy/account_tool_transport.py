"""VIGA tool decisions through saved Codex login; upstream owns execution.

This is a local transport adaptation, not the upstream API protocol. All sent
messages/tool schemas and images are retained. No API credential is requested.
"""
import base64
import copy
import hashlib
import json
import time
import types
from pathlib import Path

from harness.account_vision import account_json
from policy.agent_gateway import AgentConfig


def prepare_messages(messages, folder):
    """Keep text, roles, calls and tool feedback; replace data URLs by attachments."""
    sent=copy.deepcopy(messages);images=[];seen={}
    for message in sent:
        if not isinstance(message.get('content'),list):continue
        for i,part in enumerate(message['content']):
            if part.get('type')!='image_url':continue
            url=part['image_url']['url']
            if not url.startswith('data:image/') or ';base64,' not in url:
                raise ValueError('Account baseline requires frozen inline image evidence')
            header,encoded=url.split(';base64,',1)
            suffix={'data:image/png':'.png','data:image/jpeg':'.jpg','data:image/webp':'.webp'}.get(header)
            if suffix is None:raise ValueError('Unsupported frozen image type')
            raw=base64.b64decode(encoded,validate=True);digest=hashlib.sha256(raw).hexdigest()
            if digest not in seen:
                path=folder/f'image_{len(images)+1:03d}{suffix}';path.write_bytes(raw)
                images.append(path);seen[digest]=len(images)
            message['content'][i]={'type':'text','text':f'[Attached image {seen[digest]}]'}
    return sent,images


class CodexToolTransport:
    def __init__(self, output, reasoning_effort='medium'):
        self.output=Path(output);self.calls=0;self.reasoning_effort=reasoning_effort

    def call(self, role, client, args, num_candidates):
        if num_candidates!=1:raise ValueError('One candidate per upstream decision is required')
        tools={t['function']['name']:t['function'] for t in args.get('tools',[]) if t['type']=='function'}
        if not tools or len(tools)!=len(args.get('tools',[])):raise ValueError('Expected unique function tools')
        self.calls+=1
        folder=self.output/'account_calls'/f'{self.calls:03d}_{role}'
        folder.mkdir(parents=True,exist_ok=False)
        start=time.monotonic();event={'call':self.calls,'role':role,'model':args['model'],
            'reasoning_effort':self.reasoning_effort,'authentication':'chatgpt','API_key_used':False}
        try:
            # Same history compaction policy as the API adapter.
            from policy.visual_context import compact_visual_history
            messages,omitted=compact_visual_history(args['messages'])
            messages,images=prepare_messages(messages,folder)
            event.update(image_count=len(images),historical_images_omitted=omitted)
            (folder/'upstream_request.json').write_text(json.dumps(dict(messages=messages,tools=args['tools'],
                model=args['model'],upstream_tool_choice=args.get('tool_choice'),
                adapter_tool_choice='required; one call, matching the existing local API adapter'),indent=2))
            schema={'type':'object','properties':{'name':{'type':'string','enum':list(tools)},
                'arguments':{'type':'string'},'text':{'type':'string'}},
                'required':['name','arguments','text'],'additionalProperties':False}
            prompt=('Continue the assistant in this recorded VIGA modeling conversation. Follow its system/task '
                'instructions and latest tool feedback. Select exactly one supplied function; the upstream '
                'VIGA executor will run it. Do not execute tools yourself. Return name, arguments as a JSON '
                'object serialized into a string matching that function schema, and optional assistant text '
                '(empty string is allowed). References to attached images occur at their original message '
                'positions. No reference CAD or evaluation targets are provided.\n'
                +json.dumps({'messages':messages,'tools':args['tools']},ensure_ascii=False))
            result=account_json(folder,'decision',prompt,images,schema,
                AgentConfig(model=args['model'],reasoning_effort=self.reasoning_effort),GT_input=False)
            from jsonschema import validate
            if result['name'] not in tools:raise ValueError('Unknown function')
            arguments=json.loads(result['arguments']);validate(arguments,tools[result['name']]['parameters'])
            from openai.types.chat import ChatCompletionMessage
            call_id=f'account_{self.calls}_{role}'
            message=ChatCompletionMessage(role='assistant',content=result['text'],tool_calls=[{
                'id':call_id,'type':'function','function':{'name':result['name'],'arguments':result['arguments']}}])
            event.update(status='valid_tool_call',tool_names=[result['name']])
            return [types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])]
        except Exception as exc:
            event.update(status='failed',error_type=type(exc).__name__)
            raise
        finally:
            event['elapsed_s']=time.monotonic()-start
            transport=folder/'decision_transport.json'
            if transport.exists():event['account_usage']=json.loads(transport.read_text())
            with (self.output/'viga_account.jsonl').open('a') as log:log.write(json.dumps(event)+'\n')
