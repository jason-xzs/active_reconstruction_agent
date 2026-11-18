"""Validate original positioned SCAD calls without interpreting their geometry."""
import re


def positioned_module_name(call, declared):
    # Preserve every transform verbatim for OpenSCAD itself to evaluate. The old
    # extractor accepted exactly one translate and lost valid identity, rotation
    # and scale chains. Unsupported syntax must still fail rather than be guessed.
    name=r'[A-Za-z_][A-Za-z_0-9]*'
    transform=r'(?:translate|rotate|scale)\s*\(\s*\[[^\[\];{}]+\]\s*\)\s*'
    match=re.fullmatch(r'\s*(?:'+transform+r')*('+name+r')\s*\(\s*\)\s*;\s*',call,re.S)
    if not match or match[1] not in declared:
        raise ValueError('Unsupported or undeclared positioned call: '+call)
    return match[1]
