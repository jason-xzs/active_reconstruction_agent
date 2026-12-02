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
import ast
import re
import shutil
from pathlib import Path

from harness.account_vision import account_json
from policy.agent_gateway import AgentConfig


def escape_literal_json_backslashes(payload):
    r"""Preserve a literal backslash before a non-JSON escape character.

    For example a tool's text diff may contain \] or Python may contain a raw
    regex \s. Only their JSON serialization is escaped; the decoded field keeps
    both original characters. Malformed Unicode escapes are not guessed.
    """
    output=[];positions=[];inside=False;i=0
    while i<len(payload):
        char=payload[i]
        if char=='"':inside=not inside
        if char=='\\' and inside and i+1<len(payload):
            following=payload[i+1]
            if following not in '"\\/bfnrtu':
                output.append('\\\\');positions.append(i);i+=1;continue
            output.extend((char,following));i+=2;continue
        output.append(char);i+=1
    return ''.join(output),positions


def repair_code_string_quotes(payload, schema):
    """Escape bare JSON quotes in a final Python-code string, preserving code.

    This deliberately handles only the extra serialization layer introduced by
    this account adapter. Other malformed JSON and invalid Python remain errors.
    """
    if schema.get('properties',{}).get('code',{}).get('type')!='string':
        raise ValueError('No Python code string to normalize')
    match=re.fullmatch(r'(.*?"code"\s*:\s*)"(.*)"\s*}',payload,re.S)
    if match is None:raise ValueError('Only a final code string can be normalized')
    prefix,body=match.groups()
    # Validate the entire object outside code before accepting any repair.
    parsed=json.loads(prefix+'""}',strict=False);escaped=[];positions=[];backslashes=0
    for i,char in enumerate(body):
        if char=='"' and backslashes%2==0:
            escaped.append('\\');positions.append(match.start(2)+i)
        escaped.append(char)
        backslashes=backslashes+1 if char=='\\' else 0
    if not positions:raise ValueError('No bare code quotes found')
    code=json.loads('"'+''.join(escaped)+'"',strict=False);ast.parse(code)
    parsed['code']=code
    return parsed,positions


def function_arguments(result, tools, normalization=None):
    """Drop only undeclared top-level metadata; never invent required arguments."""
    from jsonschema import validate
    if result['name'] not in tools:raise ValueError('Unknown function')
    schema=tools[result['name']]['parameters'];removed=[]
    try:arguments=json.loads(result['arguments'])
    except json.JSONDecodeError:
        # JSON embedded inside the outer structured response can contain literal
        # newlines/tabs. Decode those characters verbatim; never rewrite Python,
        # ask for another candidate, or invent missing fields. Structural JSON
        # and function-schema errors still fail normally.
        positions=[]
        payload,backslashes=escape_literal_json_backslashes(result['arguments'])
        try:arguments=json.loads(payload,strict=False)
        except json.JSONDecodeError:
            arguments,positions=repair_code_string_quotes(payload,schema)
        if normalization is not None:
            normalization.update(bare_code_quote_positions=positions,
                literal_backslash_positions=backslashes,
                literal_control_character_positions=[i for i,c in enumerate(result['arguments']) if ord(c)<32],serialization_only=True,
                required_fields_invented=False,new_model_request=False)
            if isinstance(arguments,dict) and isinstance(arguments.get('code'),str):
                normalization['decoded_code_sha256']=hashlib.sha256(arguments['code'].encode()).hexdigest()
    if isinstance(arguments,dict) and schema.get('additionalProperties') is False:
        removed=sorted(set(arguments)-set(schema.get('properties',{})))
        arguments={k:v for k,v in arguments.items() if k not in removed}
    validate(arguments,schema)
    return arguments,removed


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
    def __init__(self, output, reasoning_effort='medium', replay_decision=None,resume_calls=False,compact_images=True,replay_prefix=None):
        self.output=Path(output);self.calls=0;self.reasoning_effort=reasoning_effort
        self.replay_decision=replay_decision
        self.compact_images=compact_images
        self.replay_prefix=Path(replay_prefix).resolve() if replay_prefix else None
        self.replayed_tool=None
        self.replay_events={}
        if self.replay_prefix and (self.replay_prefix.parent/'viga_account.jsonl').exists():
            self.replay_events={int(row['call']):row for row in map(json.loads,
                (self.replay_prefix.parent/'viga_account.jsonl').read_text().splitlines())}
        if replay_decision is not None or resume_calls:
            self.calls=max([0]+[int(p.name.split('_',1)[0]) for p in (self.output/'account_calls').iterdir() if p.is_dir() and p.name.split('_',1)[0].isdigit()])

    def call(self, role, client, args, num_candidates):
        self.replayed_tool=None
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
            messages,omitted=compact_visual_history(args['messages']) if self.compact_images else (args['messages'],[])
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
            prefix_call=self.replay_prefix/f'{self.calls:03d}_{role}' if self.replay_prefix else None
            if prefix_call is not None and prefix_call.exists():
                expected=json.loads((prefix_call/'upstream_request.json').read_text())
                current=json.loads((folder/'upstream_request.json').read_text())
                original_output=self.replay_prefix.parent
                canon=lambda value,path:json.dumps(value,sort_keys=True).replace(str(path),'<OUTPUT>')
                if canon(expected,original_output)!=canon(current,self.output):
                    raise ValueError('Saved prefix request differs; refuse to replay a decision into changed context')
                for path in images:
                    original=prefix_call/path.name
                    if not original.is_file() or original.read_bytes()!=path.read_bytes():
                        raise ValueError('Saved prefix image evidence differs')
                result=json.loads((prefix_call/'decision.json').read_text())
                (folder/'decision_replay.json').write_text(json.dumps(result,indent=2))
                event.update(saved_decision_replayed=True,new_model_request=False,replay_source=str(prefix_call))
            elif self.replay_decision is not None:
                if role!='generator':raise ValueError('Saved generator decision cannot replay as a verifier')
                result=copy.deepcopy(self.replay_decision);self.replay_decision=None
                (folder/'decision_replay.json').write_text(json.dumps(result,indent=2))
                event.update(saved_decision_replayed=True,new_model_request=False)
            else:
                result=account_json(folder,'decision',prompt,images,schema,
                    AgentConfig(model=args['model'],reasoning_effort=self.reasoning_effort),GT_input=False)
            normalization={};arguments,removed=function_arguments(result,tools,normalization)
            if event.get('replay_source'):
                self.replayed_tool=dict(role=role,name=result['name'],arguments=copy.deepcopy(arguments),
                    source=event['replay_source'])
            if normalization:
                (folder/'serialization_normalization.json').write_text(json.dumps(normalization,indent=2))
                event['serialization_normalization']=normalization
            serialized=json.dumps(arguments,ensure_ascii=False)
            if removed:
                event['ignored_undeclared_argument_keys']=removed
                (folder/'argument_normalization.json').write_text(json.dumps(dict(removed_top_level_keys=removed,
                    original_decision_preserved=True,required_fields_invented=False,executable_code_changed=False),indent=2))
            from openai.types.chat import ChatCompletionMessage
            call_id=f'account_{self.calls}_{role}'
            message=ChatCompletionMessage(role='assistant',content=result['text'],tool_calls=[{
                'id':call_id,'type':'function','function':{'name':result['name'],'arguments':serialized}}])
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

    def restore_replayed_tool_evidence(self, role, name, arguments, output):
        """Restore recorded renders/checkpoints only after an identical decision.

        Re-rendering old Blender code can differ by one pixel level even with
        identical geometry. Reuse the saved tool evidence; never loosen the
        exact photograph/context checks or sample another model decision.
        """
        if not output.get('image') or self.replayed_tool is None:return
        replay=self.replayed_tool
        if (role,name,arguments)!=(replay['role'],replay['name'],replay['arguments']):
            raise ValueError('Saved tool evidence does not match the replayed decision')
        event=self.replay_events.get(self.calls,{})
        if event.get('status')=='failed' and event.get('error_type')=='JSONDecodeError':
            # The saved decision had never reached execution; its first actual
            # tool output is new evidence, within the original round budget.
            return
        if event.get('status')!='valid_tool_call':
            raise ValueError('Saved tool evidence has no successful original decision')
        target_root=self.output.resolve();original_root=self.replay_prefix.parent
        files=[];states=set()
        for filename in output['image']:
            target=Path(filename).resolve();relative=target.relative_to(target_root)
            render_tree=(relative.parts[0]=='renders' if role=='generator'
                else relative.parts[:2]==('investigator','renders'))
            if not render_tree or target.suffix.lower() not in {'.png','.jpg','.jpeg','.webp'}:
                raise ValueError('Saved tool evidence can restore only rendered images')
            original=(original_root/relative).resolve()
            if not original.is_relative_to(original_root) or not original.is_file():
                raise ValueError('Saved tool evidence render is absent')
            files.append((original,target))
            if name=='execute_and_evaluate':states.add(original.parent/'state.blend')
        if states:
            if len(states)!=1 or not next(iter(states)).is_file():
                raise ValueError('Saved tool evidence has no unique scene checkpoint')
            files.append((next(iter(states)),target_root/'scene.blend'))
        audit=[]
        for original,target in files:
            before=hashlib.sha256(target.read_bytes()).hexdigest() if target.exists() else None
            shutil.copy2(original,target)
            audit.append(dict(source=str(original),destination=str(target),
                rerender_sha256=before,restored_sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
        with (self.output/'tool_evidence_replay.jsonl').open('a') as log:
            log.write(json.dumps(dict(call=self.calls,role=role,tool=name,
                decoded_arguments_sha256=hashlib.sha256(json.dumps(arguments,sort_keys=True).encode()).hexdigest(),
                files=audit,exact_request_checks_retained=True,new_model_request=False))+'\n')
