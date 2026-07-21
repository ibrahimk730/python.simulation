from pathlib import Path
from .runner import TrialRequest, run_trial
from .config import load_scenario
from .runner import _claims_for_scenario
from .claim_stream import write_claim_stream
import csv
def parse_seeds(spec):
    if ":" in spec:
        a,b=map(int,spec.split(":",1)); return range(a,b+1)
    return [int(x) for x in spec.split(",")]
def run_batch(scenarios, methods, seeds, output, no_animation=True):
    results=[]
    for scenario in scenarios:
        for seed in seeds:
            sc=load_scenario(scenario); stream_dir=Path(output)/"streams"; stream=stream_dir/f"{sc.scenario_id}__seed_{seed}.claims.jsonl"
            if not stream.exists(): write_claim_stream(stream,_claims_for_scenario(sc),{"scenario_id":sc.scenario_id,"map_hash":sc.map_hash,"seed":seed})
            for method in methods: results.append(run_trial(TrialRequest(Path(scenario),method,seed,claim_stream_path=stream,output_dir=Path(output),no_animation=no_animation)))
    return results

def summarize_csv(input_path, output_dir):
    rows=list(csv.DictReader(Path(input_path).open())); groups={}
    for row in rows:
        key=(row["scenario_id"],row["method_name"],row.get("ablation","full")); groups.setdefault(key,[]).append(row)
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True); path=out/"summary_by_method_scenario.csv"
    fields=["scenario_id","method_name","ablation","trials","success_rate","mean_path_length_inflation","mean_travel_time_inflation"]
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for (scenario,method,ablation), rs in sorted(groups.items()):
            vals=lambda k:[float(r[k]) for r in rs if r.get(k) not in ("", "None")]
            pi=vals("path_length_inflation"); ti=vals("travel_time_inflation")
            w.writerow({"scenario_id":scenario,"method_name":method,"ablation":ablation,"trials":len(rs),"success_rate":sum(r["mission_success"]=="True" for r in rs)/len(rs),"mean_path_length_inflation":sum(pi)/len(pi) if pi else "","mean_travel_time_inflation":sum(ti)/len(ti) if ti else ""})
    return path
