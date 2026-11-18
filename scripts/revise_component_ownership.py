"""One image-grounded agent decision on overlapping component regions, no GT."""
from _bootstrap import ROOT
import argparse,hashlib,json
from pathlib import Path
from harness.account_vision import account_json
from harness.authentication import harness_config,authentication_mode
from sensing.component_regions import resolve_component_ownership


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('partition','inputs','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    proposal=json.loads((a.partition/'proposal.json').read_text());names=[x['name'] for x in proposal['parts']]
    packet=json.loads((a.partition/'component_review/manifest.json').read_text())
    # Show every existing component card; no evaluator target, score or CAD.
    images=[a.inputs/'view_6.png',a.inputs/'view_7.png']
    images += [a.partition/'component_review'/row['detail_review_image'] for row in packet['parts'] if row.get('detail_review_image')]
    schema=dict(type='object',additionalProperties=False,required=['assignments','uncertainty'],properties=dict(
        assignments=dict(type='array',minItems=len(names),maxItems=len(names),items=dict(type='object',additionalProperties=False,
            required=['component_name','exclude_component_names','reason'],properties=dict(component_name=dict(type='string',enum=names),
                exclude_component_names=dict(type='array',items=dict(type='string',enum=names),maxItems=len(names)),reason=dict(type='string')))),
        uncertainty=dict(type='string')))
    prompt=('Review these acquired photographs and current component evidence cards. These masks and exported groups are unverified predictions. '
        'A visible shaft can disappear from its editable group when its pixels are also selected by a broad frame or panel mask. '
        'Decide explicit per-component exclude_component_names: the backend will subtract the named other masks from this component in the SAME view. '
        'Use visible ownership only. Do not use an assumed CAD split, expected count, small-mask precedence or a score. '
        'Keep all existing component names and polygons unchanged; this request ONLY resolves overlap. For example a broad frame region may need '
        'to exclude a separately selected visible peg; do not subtract the frame from the peg unless that is what the photographs show. '
        'Return one assignment for every existing component, including empty exclusions. No cycles. This cannot recover missing surfaces or bad polygons. '
        'Input proposal: '+json.dumps(proposal))
    answer=account_json(a.output,'ownership',prompt,images,schema,harness_config(authentication_mode(),'perception'))
    rows=answer['assignments']
    if sorted(r['component_name'] for r in rows)!=sorted(names):raise ValueError('Incomplete or duplicate ownership assignment')
    by_name={r['component_name']:r for r in rows}
    for part in proposal['parts']:part['exclude_component_names']=by_name[part['name']]['exclude_component_names']
    resolve_component_ownership(proposal['parts'],[{} for _ in names])
    (a.output/'proposal.json').write_text(json.dumps(proposal,indent=2))
    (a.output/'provenance.json').write_text(json.dumps(dict(source_proposal=str(a.partition/'proposal.json'),
        source_proposal_sha256=hashlib.sha256((a.partition/'proposal.json').read_bytes()).hexdigest(),
        coordinates_names_and_source_pixels_unchanged=True,GT_read=False,evaluator_inventory_supplied=False,model_invocations=1),indent=2))


if __name__=='__main__':main()
