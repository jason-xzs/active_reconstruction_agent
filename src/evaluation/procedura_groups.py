"""Validate original positioned SCAD calls without interpreting their geometry."""
import re


def positioned_module_name(call, declared):
    # Preserve every transform verbatim for OpenSCAD itself to evaluate. The old
    # extractor accepted exactly one translate and lost valid identity, rotation
    # and scale chains. Unsupported syntax must still fail rather than be guessed.
    name=r'[A-Za-z_][A-Za-z_0-9]*'
    remaining=call.strip()
    while True:
        head=re.match(r'(?:translate|rotate|scale)\s*\(',remaining)
        if not head:break
        stack=[')'];end=None
        for index in range(head.end(),len(remaining)):
            char=remaining[index]
            if char in ';{}\"\'':break
            if char in '([':stack.append({'(':')','[':']'}[char])
            elif char in ')]':
                if not stack or stack.pop()!=char:break
                if not stack:end=index;break
        if end is None:raise ValueError('Unbalanced or unsupported transform: '+call)
        arguments=remaining[head.end():end].strip()
        if not arguments.startswith('[') or not arguments.endswith(']'):
            raise ValueError('Expected an original vector transform: '+call)
        remaining=remaining[end+1:].lstrip()
    match=re.fullmatch(r'('+name+r')\s*\(\s*\)\s*;\s*',remaining,re.S)
    if not match or match[1] not in declared:
        raise ValueError('Unsupported or undeclared positioned call: '+call)
    return match[1]
