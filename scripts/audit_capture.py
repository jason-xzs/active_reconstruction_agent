"""Audit saved motion, API evidence and video timing; no new simulator run."""
from __future__ import annotations

from _bootstrap import ROOT

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


def render_packet_video(run,output):
    """Publish calibrated raw cameras together, at their recorded physics rate."""
    rows=[json.loads(line) for line in (run/'vision/packets.jsonl').read_text().splitlines()]
    if len(rows)<2:raise ValueError('Need at least two recorded packets')
    steps=np.array([r['records'][0]['step'] for r in rows])
    stride=int(np.gcd.reduce(np.diff(steps)));fps=120/stride
    panels=[];sample_indices=set(np.linspace(0,len(rows)-1,5).astype(int))
    frame_count=0
    with imageio.get_writer(output,fps=fps,codec='libx264',quality=7,macro_block_size=16) as writer:
        for i,row in enumerate(rows):
            panel=Image.new('RGB',(1536,416),'white');draw=ImageDraw.Draw(panel)
            for c,rec in enumerate(row['records']):
                pic=Image.open(rec['rgb']).convert('RGB');pic.thumbnail((512,384))
                panel.paste(pic,(c*512,32));draw.text((c*512+8,8),rec['camera'],fill='black')
            draw.text((8,399),f"step {steps[i]} | {row.get('motion_goal','')} | opening {row['gripper_opening_m']*1000:.1f} mm",fill='black')
            if i in sample_indices:panels.append(panel.copy())
            repeats=int((steps[i+1]-steps[i])/stride) if i+1<len(rows) else 1
            for _ in range(repeats):writer.append_data(np.asarray(panel));frame_count+=1
    sheet=Image.new('RGB',(1536,416*len(panels)),'white')
    for i,panel in enumerate(panels):sheet.paste(panel,(0,416*i))
    sheet.save(run/'inspection.jpg')
    return {'frames':frame_count,'fps':fps,'physical_time_seconds':frame_count/fps,
        'source_packets':len(rows),'camera_sources':'Recorded RGB; no generated observations.'}


def audit(run: Path) -> dict:
    meta = json.loads((run / "metadata.json").read_text())
    rows = [json.loads(line) for line in (run / "safety.jsonl").read_text().splitlines()]
    exploration = [row for row in rows if row["phase"] == "explore"]
    report = {"exploration_samples": len(exploration),
              "reported_held_fraction": sum(row["grasp_success"] for row in exploration) / max(1, len(exploration)),
              "initial_object_height_m": meta.get("initial_object_height_m"),
              "pure_contact": meta.get("pure_contact"),
              "assisted_fixed_joint": meta.get("contact_grasp_joint_created"),
              "left_joint_speed_max_rad_s": max(row["left_joint_speed_max"] for row in rows),
              "right_joint_speed_max_rad_s": max(row["right_joint_speed_max"] for row in rows),
              "note": "Sampled trajectory diagnostics. Held flag is a geometric heuristic, not contact-force or collision certification."}
    if exploration:
        report.update(exploration_object_z_min_m=min(row["object_xyz"][2] for row in exploration),
                      exploration_object_z_max_m=max(row["object_xyz"][2] for row in exploration))
    events = [json.loads(line) for line in (run / "agent_api.jsonl").read_text().splitlines()]
    report["api"] = {"decisions": len(events),
                     "valid": sum(event["policy_source"] == "astra_api" for event in events),
                     "with_two_rgb_images": sum(event.get("image_count") == 2 for event in events),
                     "returned_models": sorted({event.get("response_model") for event in events if event.get("response_model")})}
    for camera in ("top", "wrist"):
        counts = [int(np.load(path).sum()) for path in (run / "mask" / camera).glob("*.npy")]
        report[camera] = {"frames": len(counts), "nonempty": sum(count > 0 for count in counts),
                          "median_mask_pixels": float(np.median(counts)) if counts else 0.0}
    if (run / "rollout.mp4").exists():
        reader = imageio.get_reader(run / "rollout.mp4")
        report["video"] = {key: value for key, value in reader.get_meta_data().items()
                           if key in ("fps", "size", "duration", "codec")}
        reader.close()
    frames = sorted((run / "frames/rollout").glob("*.png"))
    if frames:
        sample = Image.open(frames[0]); width, height = sample.size
        sheet = Image.new("RGB", (width * 2, (height + 32) * 4), "white")
        phases = {row["step"]: row["phase"] for row in rows}
        for index, selected in enumerate(np.linspace(0, len(frames) - 1, 8).astype(int)):
            path = frames[selected]
            x, y = (index % 2) * width, (index // 2) * (height + 32)
            sheet.paste(Image.open(path).convert("RGB"), (x, y + 32))
            ImageDraw.Draw(sheet).text((x + 8, y + 8), f"step {path.stem} | {phases.get(int(path.stem), '')}", fill="black")
        sheet.save(run / "inspection_contact_sheet.jpg")
    (run / "capture_and_motion_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument('--inventory',type=Path,help='Audit retained grasp histories under this outputs directory')
    parser.add_argument('--registration',type=Path,help='Evaluate a completed live RGB-map capture, offline GT only')
    parser.add_argument('--gain',type=Path,help='Audit acquired evidence gain using registered RGB; no GT')
    parser.add_argument('--mesh',type=Path,help='Fixed generated mesh for --gain')
    parser.add_argument('--before-step',type=int,help='Last observation step before the action being audited')
    parser.add_argument('--after-step',type=int,help='Evaluated observation step; default last registered frame')
    parser.add_argument('--interval',action='store_true',help='Audit all registered frames after --before-step through --after-step')
    parser.add_argument('--initial-back',action='store_true',help='Evaluate initial object-frame -Z region')
    parser.add_argument('--reference-run',type=Path)
    parser.add_argument('--static-mvs',type=Path)
    parser.add_argument('--physical-capture',type=Path,help='Optional capture directory when evaluating a separate frozen proposal')
    parser.add_argument('--proposal-name',default='registration.jsonl')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--video',type=Path,help='Also publish the frozen registration capture as synchronized RGB panels')
    args=parser.parse_args()
    if sum(bool(v) for v in (args.run,args.inventory,args.registration,args.gain))!=1:parser.error('Choose --run, --inventory, --registration or --gain')
    if args.gain:
        if args.mesh is None or args.before_step is None:parser.error('--gain requires --mesh and --before-step')
        from evaluation.capture_audit import audit_acquisition_gain
        result=audit_acquisition_gain(args.gain,args.mesh,args.before_step,args.after_step,initial_back=args.initial_back,interval=args.interval)
    elif args.registration:
        if not args.reference_run or not args.static_mvs:parser.error('Registration evaluation needs --reference-run and --static-mvs')
        from evaluation.capture_audit import audit_registered_motion
        result=audit_registered_motion(args.registration,args.reference_run,args.static_mvs,
            physical_run=args.physical_capture,proposal_name=args.proposal_name)
    elif args.inventory:
        from evaluation.capture_audit import audit_grasp_history
        result=audit_grasp_history(args.inventory)
    else:result=audit(args.run)
    if args.video:
        if not args.registration:parser.error('--video requires --registration')
        result['video']=render_packet_video(args.physical_capture or args.registration,args.video)
    if args.output:args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result.get('summary',result),indent=2))
