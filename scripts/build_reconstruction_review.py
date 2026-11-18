"""Export a local, credential-free gallery of actual reconstruction evidence.

The saved prompts/conversation are an audit archive, not a claimed capture of
every dynamically compacted API request. Original RGB files are copied unchanged.
"""
from _bootstrap import ROOT
import argparse
import hashlib
import html
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--asset', type=Path, required=True)
    p.add_argument('--recording', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    asset, recording, out = a.asset.resolve(), a.recording.resolve(), a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for name in ('rgb_all', 'object_crops', 'model_inputs', 'prompts', 'agent_code', 'pipeline_code'):
        (out/name).mkdir()
    cal = json.loads((asset/'inputs/cameras.json').read_text())
    records = [json.loads(s) for s in (recording/'observations.jsonl').read_text().splitlines() if s.strip()]
    measured_path = asset/'measurement_evidence.json'
    measured = json.loads(measured_path.read_text()) if measured_path.exists() else {}
    voxel_mm = measured.get('voxel_m')
    voxel_text = f'{voxel_mm * 1000:g} mm' if voxel_mm is not None else '来源记录的'
    view_sizes = sorted({(v['width'], v['height']) for v in cal['views']})
    view_size_text = ' / '.join(f'{w}×{h}' for w, h in view_sizes)
    selected = {(v['capture_index'], v['source_camera']): v['id'] for v in cal['views']}
    manifest = {'asset': str(asset), 'recording': str(recording), 'raw_count': len(records),
                'review_view_count': len(cal['views']), 'entries': [], 'files': [],
                'scope': 'Saved evidence and prompt archive, not exact dynamically compacted API payloads. No GT inputs.'}
    cards, thumbs = [], []
    for i, rec in enumerate(records):
        source = Path(rec['rgb'])
        if not source.is_absolute():
            source = recording/source
        stem = f'{i:02d}_step{rec["step"]}_{rec["phase"]}'
        target = out/'rgb_all'/(stem+source.suffix)
        shutil.copy2(source, target)
        rgb = Image.open(target).convert('RGB')
        maskpath = Path(rec['mask_npy'])
        if not maskpath.is_absolute():
            maskpath = recording/maskpath
        mask = np.load(maskpath).astype(bool)
        if mask.shape != (rgb.height, rgb.width):
            raise ValueError('Mask/RGB size mismatch')
        ys, xs = np.where(mask)
        if not len(xs):
            raise ValueError('Empty accepted target mask')
        pad = 12
        box = (max(0, int(xs.min())-pad), max(0, int(ys.min())-pad),
               min(rgb.width, int(xs.max())+pad+1), min(rgb.height, int(ys.max())+pad+1))
        crop = rgb.crop(box)
        cropfile = out/'object_crops'/(stem+'.png')
        crop.save(cropfile)
        view = selected.get((rec['step'], rec['camera']))
        entry = dict(index=i, step=rec['step'], phase=rec['phase'], camera=rec['camera'],
                     rgb=str(target.relative_to(out)), crop=str(cropfile.relative_to(out)),
                     source_rgb=str(source), source_sha256=sha(source), copied_sha256=sha(target),
                     raw_size=list(rgb.size), bbox_xyxy=list(box), foreground_pixels=int(mask.sum()),
                     model_view_id=view, object_pose_source=rec.get('object_pose_source'),
                     registration_valid=rec.get('registration_valid'))
        assert entry['source_sha256'] == entry['copied_sha256']
        manifest['entries'].append(entry)
        label = f'{i:02d} | {rec["phase"]} | step {rec["step"]} | GPT view {view if view is not None else "not selected"}'
        cards.append(f'<figure><a href="{entry["rgb"]}"><img loading="lazy" src="{entry["crop"]}"></a><figcaption>{html.escape(label)}<br>{rgb.width}×{rgb.height}; target {box[2]-box[0]}×{box[3]-box[1]} px</figcaption></figure>')
        thumb = Image.new('RGB', (320, 354), '#eeeeee')
        crop.thumbnail((310, 310))
        thumb.paste(crop, ((320-crop.width)//2, (312-crop.height)//2))
        ImageDraw.Draw(thumb).text((5, 316), label.replace(' | ', '\n'), fill='black')
        thumbs.append(thumb)
    sheet = Image.new('RGB', (320*6, 354*((len(thumbs)+5)//6)), 'white')
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i%6)*320, (i//6)*354))
    sheet.save(out/'all_inputs_contact_sheet.jpg', quality=94)
    for path in sorted((asset/'inputs').iterdir()):
        if path.suffix in ('.png', '.json'):
            shutil.copy2(path, out/'model_inputs'/path.name)
    for name in ('generator_prompt.txt', 'verifier_prompt.txt'):
        shutil.copy2(asset/name, out/'prompts'/name)
    audited=sorted((asset/'request_audit').glob('*.json'))
    if audited:
        # Transport has already removed binary images, encrypted reasoning and
        # credentials. Reapply the same redactor when exporting for browsing.
        from runtime.request_audit import redact_binary
        directory=out/'prompts/request_audit';directory.mkdir()
        manifest['request_audits']=[]
        for path in audited:
            report=redact_binary(json.loads(path.read_text()))
            target=directory/path.name;target.write_text(json.dumps(report,indent=2,ensure_ascii=False))
            manifest['request_audits'].append(dict(path=str(target.relative_to(out)),sha256=sha(target),
                call=report['call'],role=report['role']))
    # Retain readable message text and tool arguments, omit binary image data,
    # encrypted reasoning and transport metadata. These files contain no env.
    memory = json.loads((asset/'generator_memory.json').read_text())
    text = ['# Saved generator conversation\n\nNot exact wire requests: the adapter dynamically compacts context and appends current state.\n']
    for n, message in enumerate(memory):
        text.append(f'\n## Message {n}: {message.get("role")}\n')
        content = message.get('content')
        if isinstance(content, str):
            text.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get('type') == 'text':
                    text.append(item.get('text', ''))
                else:
                    text.append('[Image attachment omitted; see model_inputs and original asset renders.]')
        for call in message.get('tool_calls', []):
            fn = call.get('function', {})
            text.append('\nTool: '+fn.get('name', '')+'\n'+str(fn.get('arguments', '')))
    (out/'prompts/saved_conversation.md').write_text('\n\n'.join(text))
    shutil.copy2(asset/'accepted.py', out/'agent_code/accepted.py')
    shutil.copytree(asset/'scripts', out/'agent_code/executions')
    # Tool inspections are additional image inputs, distinct from the initial
    # eight review views. Preserve their native crops and evidence reports.
    for folder in ('acquired_image_inspections', 'appearance_pair_inspections', 'observed_texture_plans', 'measured_planar_edits'):
        if (asset/folder).is_dir():
            destination=out/('model_inputs' if folder in ('acquired_image_inspections','appearance_pair_inspections') else 'agent_code')/folder
            shutil.copytree(asset/folder,destination)
            manifest[folder]=[str(f.relative_to(out)) for f in sorted(destination.rglob('*')) if f.is_file()]
    for rel in ('scripts/online_model_step.py', 'src/policy/viga_adapter.py', 'src/policy/online_generation.py',
                'scripts/blender_viga_render.py', 'scripts/blender_observed_texture.py',
                'src/policy/observed_texture_plan.py', 'src/geometry/texture_sampling.py',
                'src/policy/visual_context.py', 'src/policy/acquired_image_tool.py',
                'src/policy/appearance_pair_tool.py','scripts/blender_render_acquired_view.py',
                'src/geometry/native_photo_patch.py','scripts/blender_native_photo_patch.py',
                'src/geometry/retained_texture_atlas.py'):
        source = asset/'source_snapshot'/rel
        provenance = 'asset_frozen_source'
        data=None
        if not source.exists():
            for parent in asset.parents:
                if parent==ROOT:break
                archive=parent/'source_snapshot.zip';meta=parent/'source_manifest.json'
                if not archive.is_file() or not meta.is_file():continue
                expected=json.loads(meta.read_text()).get('files_sha256',{}).get(rel)
                if expected is None:continue
                with zipfile.ZipFile(archive) as z:data=z.read(rel)
                if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Execution archive hash mismatch: '+rel)
                source=str(archive)+'#'+rel;provenance='parent_verified_execution_archive';break
            if data is None:
                source = ROOT/rel
                provenance = 'current_source_not_historical'
        target = out/'pipeline_code'/rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if data is not None:target.write_bytes(data)
        else:shutil.copy2(source, target)
        manifest['files'].append(dict(path=str(target.relative_to(out)), source=str(source), sha256=sha(target), provenance=provenance))
    manifest['prompt_chars'] = {n: len((out/'prompts'/n).read_text()) for n in ('generator_prompt.txt', 'verifier_prompt.txt')}
    if audited:
        from audit_acquired_image_delivery import audit
        delivery=audit(asset,tool_names=('inspect_acquired_image','inspect_appearance_pair'))
        (out/'prompts/acquired_image_delivery.json').write_text(json.dumps(delivery,indent=2))
        manifest['native_crop_delivery']={k:delivery[k] for k in
            ('requested_crops','checked_next_requests','delivered_in_next_request','missing_from_next_request')}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    page = '<!doctype html><meta charset="utf-8"><title>玩偶重建真实输入</title><style>body{font:16px system-ui;margin:24px;background:#f4f5f7}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}figure{margin:0;padding:12px;background:white}img{width:100%;height:320px;object-fit:contain}figcaption{font-size:13px;overflow-wrap:anywhere}</style>'
    page += f'<h1>玩偶重建真实输入</h1><p>{len(records)} 张原始单腕 RGB-D 采纳记录；点击目标裁图查看未经修改的原始 RGB。GPT 主要审看 {len(cal["views"])} 个选定视角，编号见下方。裁图只用于浏览，未替换实验输入。</p><p><a href="README.md">流程与限制</a> · <a href="all_inputs_contact_sheet.jpg">全部照片联系表</a> · <a href="model_inputs/">实际模型输入</a> · <a href="prompts/generator_prompt.txt">生成 prompt</a> · <a href="prompts/verifier_prompt.txt">评审 prompt</a> · <a href="agent_code/accepted.py">最后接受的增量代码</a> · <a href="manifest.json">来源和哈希</a></p><main>'
    (out/'index.html').write_text(page+''.join(cards)+'</main>')
    with (out/'index.html').open('a') as stream:
        stream.write('<h2>Agent 后续请求的照片与编辑</h2><p>下列裁图由 Agent 调用工具请求，属于已有照片，不是机器人补拍；工具返回不保证图像进入后续模型请求。若有请求记录，请核对 <a href="prompts/acquired_image_delivery.json">近照送达审计</a>。编辑计划不等于验收通过。</p><ul>'+''.join(
            f'<li><a href="{html.escape(path)}">{html.escape(path)}</a></li>'
            for key in ('acquired_image_inspections','appearance_pair_inspections','observed_texture_plans','measured_planar_edits')
            for path in manifest.get(key,[]) if Path(path).suffix in ('.json','.py','.png','.jpg'))+'</ul>')
    if audited:
        with (out/'index.html').open('a') as stream:
            stream.write('<h2>实际发送前的请求文字</h2><p>动态压缩及 Responses 转换后保存；图片和加密内容仅保留哈希。</p><ul>'+''.join(
                f'<li><a href="{r["path"]}">{html.escape(Path(r["path"]).name)}</a></li>' for r in manifest['request_audits'])+'</ul>')
    (out/'README.md').write_text(f'''# 玩偶重建证据浏览包

[打开图库](index.html) · [{len(records)} 图联系表](all_inputs_contact_sheet.jpg) · [原始 RGB](rgb_all/) · [目标近裁图](object_crops/)

来源：`{recording}`；待检查资产：`{asset}`。原物理任务失败，之后使用保存照片离线修复；这不是成功物理闭环。原图逐文件复制并验证 SHA256，没有补画、增亮、生成纹理或加入参考扫描。

## 实际数据路径

1. 单右腕相机抓取前/持物拍摄 → 掩码、RGB-D 注册 → {len(records)} 张采纳记录；原始深度/位姿仍在来源目录。
2. 全部有效 RGB-D 以{voxel_text}体素融合测量表面。{len(cal['views'])} 张经视角选择的照片裁剪到 {view_size_text}，配原始场景/掩码，供模型主要审图。[实际输入](model_inputs/)、[选择记录](model_inputs/view_selection.json)。metric candidate 和 metric selected 是互斥路由，不能只把其中一类计作已采照片。若载入旧场景，其原始融合分辨率还须查种子来源；此处记录的是本轮测量候选。
3. 初始表面先由所采 RGB 赋色，后续载入已接受 Blender 场景。模型通过检查工具、Blender 代码编辑和独立评审迭代；数值工具的输入与模型审图子集并不相同。此次补面可读取全 {len(records)} 条记录。
4. 此资产最终为 authored 模式：导出烘焙当前材质，不会在每轮偷偷用 RGB 覆盖 Agent 修改。`texture_report.observations=0` 表示此次导出没有重新投影 RGB，不表示从未使用照片。
5. 代码执行 → 几何/测量回归门 → 当前渲染与照片对比 → 下一次编辑/补拍/结束。完整外观未通过，未替换主候选。

## prompt 与代码

- [实际保存的生成系统 prompt](prompts/generator_prompt.txt)：{manifest['prompt_chars']['generator_prompt.txt']} 字符；[评审系统 prompt](prompts/verifier_prompt.txt)：{manifest['prompt_chars']['verifier_prompt.txt']} 字符。
- [保存的文字对话与工具调用](prompts/saved_conversation.md)。已去掉图像 base64/加密 reasoning；不是逐请求原始网络载荷。实际发送时还会动态压缩旧上下文、追加当前资产和工具 schema。
- [最后接受的增量编辑](agent_code/accepted.py)、[各次执行代码](agent_code/executions/)。增量代码依赖上一次接受的场景和注入的编辑工具，不是可单独从空场景执行的完整建模脚本；原 `scene.blend` 和 checkpoint 在资产来源目录。
- [流程代码](pipeline_code/)；每份代码是冻结版还是当前版，见 [manifest](manifest.json)。

本包不包含 API 凭据、完整账本或真实参考资产。照片够不够、投影是否准、材质是否被正确改写，需要分开诊断；增加 prompt 长度本身不能保证改善。
''')
    if audited:
        with (out/'README.md').open('a') as stream:
            stream.write(f'\n## 实际请求审计\n\n本次另保存了 {len(audited)} 份[实际发送前请求](prompts/request_audit/)，包含动态压缩后的文字和工具 schema；图片/加密内容已替换为哈希，不含凭据。这不是原始网络字节转储，也不能倒推旧试验没有保存的请求。\n')
    print(json.dumps(dict(output=str(out), raw_images=len(records), model_views=len(cal['views']), prompt_chars=manifest['prompt_chars']), ensure_ascii=False))


if __name__ == '__main__':
    main()
