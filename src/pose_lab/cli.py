"""Command-line interface: demo, analyze, classify, angles, compare, validate, render."""
from __future__ import annotations
import argparse, json, sys
from .api import PoseLab
from .dataset import load_pose_json
from .models import standing_pose
from .reporting import markdown_report

def build_parser():
    p=argparse.ArgumentParser(prog="pose-lab",description="Pose Estimation Lab CLI")
    sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("demo",help="analyze built-in demo poses")
    for name,help_text in [("analyze","full JSON report for a pose file"),
                           ("classify","classify a pose file"),
                           ("angles","joint angles for a pose file"),
                           ("validate","validate a pose file"),
                           ("render","ASCII skeleton for a pose file"),
                           ("report","Markdown report for a pose file")]:
        sp=sub.add_parser(name,help=help_text); sp.add_argument("file")
    cmp_p=sub.add_parser("compare",help="compare predicted vs ground-truth pose files")
    cmp_p.add_argument("pred"); cmp_p.add_argument("ground_truth")
    return p

def main(argv=None):
    args=build_parser().parse_args(argv)
    lab=PoseLab()
    try:
        if args.command=="demo":
            for pose in lab.demo_poses():
                print(f"{pose.pose_id}: {lab.classify(pose)} "
                      f"(confidence {pose.mean_confidence():.2f})")
            print(); print(lab.render_ascii(standing_pose()))
            return 0
        if args.command=="compare":
            result=lab.compare(load_pose_json(args.pred),load_pose_json(args.ground_truth))
            print(json.dumps(result,indent=2)); return 0
        pose=load_pose_json(args.file)
        if args.command=="analyze": print(json.dumps(lab.analyze(pose),indent=2))
        elif args.command=="classify": print(lab.classify(pose))
        elif args.command=="angles":
            for joint,angle in sorted(lab.angles(pose).items()):
                print(f"{joint}: {angle:.2f}")
        elif args.command=="validate":
            issues=lab.validate(pose,require_all=True)
            if issues:
                print("\n".join(issues)); return 1
            print("valid")
        elif args.command=="render": print(lab.render_ascii(pose))
        elif args.command=="report": print(markdown_report(pose))
        return 0
    except (OSError,ValueError,KeyError) as exc:
        print(f"error: {exc}",file=sys.stderr); return 2

if __name__=="__main__":
    raise SystemExit(main())
