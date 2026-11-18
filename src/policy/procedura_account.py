"""Local saved-account transport; the upstream Procedura agent owns its loop."""
import argparse
import json
import time
from pathlib import Path

from jsonschema import validate
from harness.account_vision import account_json
from harness.authentication import harness_config
from policy.account_tool_transport import prepare_messages


def validate_decision(decision, request):
    definitions = {}
    for tool in request.get('tools', []):
        if tool.get('type') != 'function':
            raise ValueError('Only original function tools are supported')
        function = tool['function']
        if function['name'] in definitions:
            raise ValueError('Duplicate function name')
        definitions[function['name']] = function
    calls = decision['tool_calls']
    choice = request.get('tool_choice', 'auto' if definitions else 'none')
    if choice == 'none' and calls:
        raise ValueError('Tools forbidden for this upstream request')
    if (choice == 'required' or isinstance(choice, dict)) and not calls:
        raise ValueError('Upstream requires a function call')
    if request.get('parallel_tool_calls') is False and len(calls) > 1:
        raise ValueError('Upstream forbids parallel tool calls')
    for call in calls:
        if call['name'] not in definitions:
            raise ValueError('Unknown upstream function')
        if isinstance(choice, dict) and call['name'] != choice['function']['name']:
            raise ValueError('Wrong forced upstream function')
        validate(json.loads(call['arguments']), definitions[call['name']]['parameters'])
    if not calls:
        if not decision['text'].strip():
            raise ValueError('Empty assistant response')
        fmt = request.get('response_format', {})
        if fmt.get('type') in ('json_object', 'json_schema'):
            value = json.loads(decision['text'])
            if fmt['type'] == 'json_schema':
                validate(value, fmt['json_schema']['schema'])
            elif not isinstance(value, dict):
                raise ValueError('Expected JSON object')


def decide(request, folder, reviewer=account_json):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    config = harness_config('chatgpt', 'reconstruction')
    if request['model'] != config.model:
        raise ValueError('Upstream model differs from the selected account model')
    if request.get('reasoning_effort', config.reasoning_effort) != config.reasoning_effort:
        raise ValueError('Upstream reasoning effort differs from the selected account setting')
    messages, images = prepare_messages(request['messages'], folder)
    supplied = dict(request, messages=messages)
    (folder/'upstream_request.json').write_text(json.dumps(supplied, ensure_ascii=False, indent=2))
    schema = {'type': 'object', 'properties': {
        'text': {'type': 'string'},
        'tool_calls': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'name': {'type': 'string'}, 'arguments': {'type': 'string'}},
            'required': ['name', 'arguments'], 'additionalProperties': False}}},
        'required': ['text', 'tool_calls'], 'additionalProperties': False}
    prompt = (
        'Continue the assistant in this recorded Procedura conversation. Follow its system/task '
        'instructions, original tool schemas, tool_choice, response_format and latest tool results. '
        'The original Procedura executor, not you, executes function calls. Return assistant text '
        'and tool_calls. Each arguments field must be a JSON object serialized as a string matching '
        'that function schema. An empty tool_calls array is valid when tools are not required; '
        'text may be empty when a tool is selected. Do not execute local tools. '
        'Images retain their original message positions through attachment markers. '
        'No reference CAD or evaluation scores are supplied.\n' + json.dumps(supplied, ensure_ascii=False))
    start = time.monotonic()
    decision = reviewer(folder, 'decision', prompt, images, schema, config, GT_input=False)
    try:
        validate(decision, schema)
        validate_decision(decision, request)
    except Exception as error:
        (folder/'validation.json').write_text(json.dumps(dict(valid=False,
            error_type=type(error).__name__, detail=str(error)[:1000]), indent=2))
        raise
    (folder/'validation.json').write_text(json.dumps(dict(valid=True)))
    output = []
    if decision['text']:
        output.append({'type': 'message', 'content': [{'type': 'output_text', 'text': decision['text']}]})
    for index, call in enumerate(decision['tool_calls']):
        output.append({'type': 'function_call', 'call_id': f'{folder.name}_{index}', **call})
    transport = json.loads((folder/'decision_transport.json').read_text())
    usage = transport['reported_terminal_usage']
    result = dict(id=folder.name, model=config.model, status='completed', output=output,
        usage={'input_tokens': sum(u.get('input_tokens', 0) for u in usage),
               'output_tokens': sum(u.get('output_tokens', 0) for u in usage)})
    result['usage']['total_tokens'] = sum(result['usage'].values())
    (folder/'response.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    (folder/'summary.json').write_text(json.dumps(dict(authentication='chatgpt', API_key_used=False,
        elapsed_s=time.monotonic()-start, image_count=len(images),
        tool_names=[c['name'] for c in decision['tool_calls']], usage=transport), indent=2))
    return result


def main():
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, required=True)
    args = parser.parse_args()
    result = decide(json.load(sys.stdin), args.folder)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
