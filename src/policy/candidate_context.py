"""Lossless table encoding of repeated candidate/state records for the model."""
import json


def record_table(records):
    """Keep every value and record order; share repeated keys and constants.

    Missing fields differ from null. Group only contiguous equal key sets, so
    the original candidate order and complete identifiers remain recoverable.
    """
    groups=[]
    for row in records:
        keys=tuple(sorted(row))
        if not groups or groups[-1][0]!=keys:groups.append((keys,[]))
        groups[-1][1].append(row)
    tables=[]
    for keys,rows in groups:
        common={k:rows[0][k] for k in keys if all(
            json.dumps(row[k],sort_keys=True)==json.dumps(rows[0][k],sort_keys=True) for row in rows)}
        columns=[k for k in keys if k not in common]
        tables.append(dict(common_fields=common,columns=columns,rows=[[row[k] for k in columns] for row in rows]))
    return dict(encoding='Each row inherits common_fields; row values follow columns. Groups and rows retain original order.',groups=tables)


def candidate_context(observation,candidates):
    observed=dict(observation)
    for key in ('rejected_views','registered_view_history'):
        rows=observed.get(key)
        if isinstance(rows,list) and rows and all(isinstance(r,dict) for r in rows):
            observed[key]=record_table(rows)
    return observed,record_table(candidates)
