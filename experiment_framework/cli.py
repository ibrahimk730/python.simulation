import argparse
from pathlib import Path
from .config import load_scenario
from .runner import TrialRequest, run_trial
from .batch import run_batch, parse_seeds, summarize_csv
from .claim_stream import write_claim_stream

def main(argv=None):
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="command",required=True)
    run=sub.add_parser("run"); run.add_argument("--scenario",required=True); run.add_argument("--method",required=True); run.add_argument("--claim-stream"); run.add_argument("--output",default="results"); run.add_argument("--no-animation",action="store_true")
    rec=sub.add_parser("record"); rec.add_argument("--scenario",required=True); rec.add_argument("--seed",type=int); rec.add_argument("--output",required=True)
    bat=sub.add_parser("batch"); bat.add_argument("--scenarios",nargs="+",required=True); bat.add_argument("--methods",nargs="+",required=True); bat.add_argument("--seeds",required=True); bat.add_argument("--output",default="results"); bat.add_argument("--no-animation",action="store_true")
    summ=sub.add_parser("summarize"); summ.add_argument("--input",required=True); summ.add_argument("--output",required=True)
    args=p.parse_args(argv)
    if args.command=="summarize": summarize_csv(args.input,args.output); return 0
    if args.command=="run":
        run_trial(TrialRequest(Path(args.scenario),args.method,args.seed if hasattr(args,"seed") else None,Path(args.claim_stream) if args.claim_stream else None,Path(args.output),args.no_animation)); return 0
    if args.command=="record":
        s=load_scenario(args.scenario); from .runner import _claims_for_scenario
        out=Path(args.output); resolved_seed=args.seed or s.seed; name=f"{s.scenario_id}__seed_{resolved_seed}.claims.jsonl"; write_claim_stream(out/name,_claims_for_scenario(s,resolved_seed),{"scenario_id":s.scenario_id,"map_hash":s.map_hash,"seed":resolved_seed}); return 0
    run_batch(args.scenarios,args.methods,parse_seeds(args.seeds),args.output,args.no_animation); return 0
if __name__=="__main__": raise SystemExit(main())
