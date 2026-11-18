"""Join physical-part correspondence with actual Blender edit verification."""
from _bootstrap import ROOT
import argparse
import json
from pathlib import Path


def summarize(correspondence, edits, visible=True):
    association=correspondence.get('visible_exterior') if visible else correspondence
    if association is None:
        raise ValueError('Visible exterior correspondence is required')
    audit={row.get('source_component_id',row['target']):row for row in edits['results']}
    if len(audit)!=len(edits['results']):raise ValueError('Duplicate component identities in edit audit')
    operations=('dimension','placement','removal','material')
    rows=[]
    for match in association['matches']:
        if match.get('reference') is None:
            continue
        if visible and match.get('reference_visible_samples',0)<32:
            continue
        identity=match['accepted']
        verification=audit.get(match.get('predicted'),{})
        measured=dict(verification.get('operations',{}))
        measured['placement']=measured.get('translation',measured.get('placement'))
        rows.append(dict(reference=match['reference'],predicted=match.get('predicted'),
            identity_accepted=identity,
            correct_edits={op:bool(identity and measured.get(op) is True) for op in operations}))
    expected=association['visible_reference_parts'] if visible else correspondence['reference_parts']
    # Some full-surface legacy reports omit unmatched reference rows.
    missing=max(0,expected-len(rows))
    counts={op:sum(r['correct_edits'][op] for r in rows) for op in operations}
    return dict(reference_parts=expected,unmatched_reference_rows=missing,parts=rows,
        correct_edit_counts=counts,
        correct_edit_fractions={op:n/expected if expected else None for op,n in counts.items()},
        all_parts_correctly_editable=bool(expected) and all(n==expected for n in counts.values()),
        scope='An editable but wrongly identified region does not pass. Denominators are reference parts, not the number of exported groups. Visible and complete-surface audits remain distinct.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--correspondence',type=Path,required=True)
    p.add_argument('--edits',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    report=summarize(json.loads(a.correspondence.read_text()),json.loads(a.edits.read_text()))
    a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='parts'}))


if __name__=='__main__':main()
