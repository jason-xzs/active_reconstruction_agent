"""Compare launch bytes, archived sources, executed checkout and model rounds."""
from _bootstrap import ROOT
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import zipfile


def audit(run,code_root=None):
    explicit_code_root=code_root is not None
    run=Path(run);manifest=json.loads((run/'source_manifest.json').read_text())
    if code_root is None:
        code_root=manifest.get('execution_code_root')
        if not code_root:
            candidates=[Path(a).parent.parent for a in manifest.get('command',[])
                        if a.endswith('.py') and Path(a).parent.name in ('src','scripts')]
            code_root=candidates[0] if candidates else ROOT
    code_root=Path(code_root);changed=[];archive_errors=[];round_errors=[]
    retired={}
    historical_mode='archived_execution_and_retirement_record'
    if not code_root.exists() and str(code_root)==manifest.get('execution_code_root'):
        record=run/'source_retirement.json'
        candidate=json.loads(record.read_text()) if record.exists() else {}
        retired=candidate if candidate.get('source_archive') else manifest.get('execution_copy_retired',{})
    # Early launches recorded the executed script in `command`, before a
    # separate execution_code_root field existed. Their actual checkouts were
    # archived and byte-verified by the one-time migration.
    migration=ROOT/'archive/legacy_cleanup.json'
    if not retired and not code_root.exists() and not explicit_code_root and migration.exists():
        for record in json.loads(migration.read_text()).get('retired_checkouts',[]):
            if record['old_path']!=str(code_root):continue
            archive_path=ROOT/record['archive']
            valid=archive_path.is_file() and hashlib.sha256(archive_path.read_bytes()).hexdigest()==record['sha256']
            retired={'source_archive':str(archive_path),'verified_before_retirement':valid}
            break
    completion=run/'source_integrity_at_completion.json'
    if not retired and not explicit_code_root and not manifest.get('execution_code_root') and completion.exists():
        record=json.loads(completion.read_text())
        valid=(record.get('all_launch_files_unchanged') is True and record.get('final') is True
            and record.get('code_root')==str(code_root) and record.get('checked_files')==len(manifest['files_sha256']))
        retired={'source_archive':str(run/'source_snapshot.zip'),'verified_before_retirement':valid}
        historical_mode='historical_completion_record_and_launch_archive'
    historical=bool(retired)
    historical_valid=retired.get('verified_before_retirement') is True
    executed_archive=None
    if historical:
        recorded=Path(retired.get('source_archive','/nonexistent'))
        if not recorded.is_absolute():recorded=ROOT/recorded
        if recorded.is_file():executed_archive=zipfile.ZipFile(recorded)
        else:historical_valid=False
    with zipfile.ZipFile(run/'source_snapshot.zip') as archive:
        for relative,expected in manifest['files_sha256'].items():
            path=code_root/relative
            if historical:
                if (executed_archive is None or relative not in executed_archive.namelist()
                        or hashlib.sha256(executed_archive.read(relative)).hexdigest()!=expected):changed.append(relative)
            elif not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:changed.append(relative)
            if relative not in archive.namelist() or hashlib.sha256(archive.read(relative)).hexdigest()!=expected:archive_errors.append(relative)
    if executed_archive is not None:executed_archive.close()
    for path in sorted(run.glob('models/round_*/source_sha256.json')):
        for relative,digest in json.loads(path.read_text()).items():
            if manifest['files_sha256'].get(relative)!=digest:
                round_errors.append({'round':path.parent.name,'file':relative})
    state=json.loads((run/'status.json').read_text())['state']
    report={'code_root':str(code_root),'checked_at_utc':datetime.now(timezone.utc).isoformat(),
        'state':state,'final':state not in ('queued','running','waiting_key'),
        'checked_files':len(manifest['files_sha256']),'changed_files':changed,
        'archive_mismatches':archive_errors,'model_round_source_mismatches':round_errors,
        'all_launch_files_unchanged':not (changed or archive_errors or round_errors) and (not historical or historical_valid),
        'verification_mode':historical_mode if historical else 'live_execution_copy',
        'live_execution_copy_present':code_root.is_dir() and not historical,
        'frozen_execution':bool(manifest.get('execution_code_root')),
        'scope':(('Historical completion audit plus launch archive and per-round hashes; current development source is not the executed historical source. ' if historical_mode=='historical_completion_record_and_launch_archive' else 'Archived executed bytes, launch archive, per-round hashes and recorded pre-retirement verification; no live-copy equality claim. ') if historical else 'Equality of current executed source, launch archive and recorded per-round sources. ')+'Shared assets, weights and installed dependencies are not a hermetic snapshot; this is not proof of reconstruction quality.'}
    (run/'source_integrity_audit.json').write_text(json.dumps(report,indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--code-root',type=Path)
    a=p.parse_args();r=audit(a.run,a.code_root);print(json.dumps(r,indent=2));raise SystemExit(0 if r['all_launch_files_unchanged'] else 2)
