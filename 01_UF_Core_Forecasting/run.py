"""Portable entry point for the proposed manuscript reproduction attachment."""
from pathlib import Path
import argparse,subprocess,sys
ROOT=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('verify',help='Verify every distributed file against manifest SHA-256')
    p=sub.add_parser('replay',help='Recompute fixed-forecast summary/ranking/A-B-C arithmetic, no fitting')
    p.add_argument('--out-dir',type=Path,required=True)
    p=sub.add_parser('revision-replay',help='Recompute episode-contribution groups and ranks/summaries from saved nine-variant scores; no resegmentation')
    p.add_argument('--out-dir',type=Path,required=True)
    p=sub.add_parser('public-process',help='Parse externally supplied public original files, no local data')
    p.add_argument('--raw-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--reference-dir',type=Path)
    p=sub.add_parser('public-segmentation-check',help='Independently rebuild public origin eligibility, fixed historical predictions, nine segmentations and both-target scores from processed minutes')
    p.add_argument('--processed-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p=sub.add_parser('e06-audit',help='Audit saved four-candidate E06 loss tables, selection arithmetic and reconstructed token memberships; no fitting')
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--split-dir',type=Path)
    p=sub.add_parser('e06-reconstruct-splits',help='Reconstruct E06 split IDs from authorized frozen workspace and verify original hashes; no fitting')
    p.add_argument('--workspace-dir',type=Path,required=True)
    p.add_argument('--out-dir',type=Path,required=True)
    p.add_argument('--token-key-file',type=Path)
    args=parser.parse_args()
    if args.command=='verify':cmd=[sys.executable,'-B',str(ROOT/'public_code/verify_manifest.py')]
    elif args.command=='replay':cmd=[sys.executable,'-B',str(ROOT/'public_code/replay_summaries.py'),'--package-dir',str(ROOT),'--out-dir',str(args.out_dir)]
    elif args.command=='revision-replay':cmd=[sys.executable,'-B',str(ROOT/'public_code/revision_replay.py'),'--package-dir',str(ROOT),'--out-dir',str(args.out_dir)]
    elif args.command=='public-segmentation-check':cmd=[sys.executable,'-B',str(ROOT/'public_code/public_segmentation_check.py'),'--processed-dir',str(args.processed_dir),'--out-dir',str(args.out_dir)]
    elif args.command=='e06-audit':
        cmd=[sys.executable,'-B',str(ROOT/'public_code/e06_audit.py'),'--out-dir',str(args.out_dir)]
        if args.split_dir:cmd+=['--split-dir',str(args.split_dir)]
    elif args.command=='e06-reconstruct-splits':
        cmd=[sys.executable,'-B',str(ROOT/'public_code/e06_reconstruct_splits.py'),'--workspace-dir',str(args.workspace_dir),'--out-dir',str(args.out_dir)]
        if args.token_key_file:cmd+=['--token-key-file',str(args.token_key_file)]
    else:
        cmd=[sys.executable,'-B',str(ROOT/'public_code/public_process.py'),'--raw-dir',str(args.raw_dir),'--out-dir',str(args.out_dir)]
        if args.reference_dir:cmd+=['--reference-dir',str(args.reference_dir)]
    subprocess.run(cmd,check=True)
if __name__=='__main__':main()
