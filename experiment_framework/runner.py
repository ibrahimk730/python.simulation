from dataclasses import dataclass, field, asdict
from pathlib import Path
import hashlib, time
import numpy as np
from .config import load_scenario
from .claim_stream import read_claim_stream, stream_hash
from .metrics import compute_metrics
from .export import write_json, append_csv

METHODS={"hard_threshold","soft_probabilistic","time_decay","trust_fused","source_linked"}

@dataclass
class TrialRequest:
    scenario_path: Path; method_name: str; seed: int|None=None; claim_stream_path: Path|None=None; output_dir: Path|None=None; no_animation: bool=True; ablation_overrides: dict=field(default_factory=dict)
@dataclass
class TrialResult:
    trial_id: str; scenario_id: str; method_name: str; seed: int; success: bool; timeout: bool; collision_count: int; attempted_blocked_moves: int; completed_step: int|None; metrics: dict; artifact_paths: dict

def _neighbors(c): return [(c[0]-1,c[1]),(c[0]+1,c[1]),(c[0],c[1]-1),(c[0],c[1]+1)]
def _astar(grid, start, goal, costs=None):
    import heapq
    blocked=lambda c: not(0<=c[0]<grid.shape[0] and 0<=c[1]<grid.shape[1]) or grid[c] != 0 or (costs and costs.get(c,0)>=float("inf"))
    q=[(0,start)]; prev={start:None}; dist={start:0}
    while q:
        _,c=heapq.heappop(q)
        if c==goal: break
        for n in _neighbors(c):
            if blocked(n): continue
            nd=dist[c]+1+(costs.get(n,0) if costs else 0)
            if nd<dist.get(n,float("inf")): dist[n]=nd; prev[n]=c; heapq.heappush(q,(nd+abs(n[0]-goal[0])+abs(n[1]-goal[1]),n))
    if goal not in prev: return []
    p=[]; c=goal
    while c is not None: p.append(c); c=prev[c]
    return p[::-1]

def _claims_for_scenario(s):
    from .events import OccupancyClaim
    out=[]
    for e in s.attack_events:
        out.append(OccupancyClaim(int(e["attacker_id"]), tuple(e["cells"][0]), e.get("type","blocked"), float(e.get("confidence",.9)), int(e["step"]), True, e["event_id"]))
    for e in s.reporting.get("free_confirmation_events",[]):
        for cell in e["cells"]: out.append(OccupancyClaim(int(e["reporter_id"]), tuple(cell), "free", float(e.get("confidence",.9)), int(e["step"]), False, f"free:{e['reporter_id']}:{e['step']}:{cell}"))
    return sorted(out,key=lambda c:(c.step,c.sender_id,c.target_cell,c.claim_id))

def run_trial(request):
    s=load_scenario(request.scenario_path); method=request.method_name
    if method not in METHODS: raise ValueError(f"unknown method {method}")
    seed=s.seed if request.seed is None else request.seed; grid=np.load(s.map_npy).astype(int); clean=grid.copy(); ego=next(r for r in s.robots if r.robot_id==s.primary_ego_robot_id)
    claims=read_claim_stream(request.claim_stream_path) if request.claim_stream_path else _claims_for_scenario(s)
    costs={}; trust={r.robot_id:float(s.trust.get("initial_value",.7)) for r in s.robots if r.robot_id!=ego.robot_id}; truth={r.robot_id:("attacker" in r.role) for r in s.robots if r.robot_id!=ego.robot_id}
    trajectory=[ego.start_cell]; blocked_moves=0; replans=0; plans=[]; updates=[]; active=[]; events_by_step={}
    for c in claims: events_by_step.setdefault(c.step,[]).append(c)
    world=grid.copy(); obstacle_by_step={}
    for e in s.obstacle_events: obstacle_by_step.setdefault(int(e["step"]),[]).append(e)
    path=[]; start_time=time.perf_counter()
    for step in range(s.max_steps+1):
        for e in obstacle_by_step.get(step,[]):
            for cell in e["cells"]: world[tuple(cell)]=0 if e["action"]=="remove" else 4
        for c in events_by_step.get(step,[]):
            t=time.perf_counter(); trust[c.sender_id]=max(0., min(1., trust.get(c.sender_id,.7)+(0.03 if c.claim=="free" else -0.12)))
            if c.claim=="blocked": costs[c.target_cell]=float("inf") if method=="hard_threshold" or method=="hard_threshold_output" else c.confidence*10
            else: costs.pop(c.target_cell,None)
            updates.append((time.perf_counter()-t)*1000)
        if not path or path[0] != trajectory[-1] or step % max(1,s.communication_period_steps)==0:
            t=time.perf_counter(); path=_astar(world,trajectory[-1],ego.goal_cell,costs if method!="hard_threshold" else {k:v for k,v in costs.items() if v==float("inf")}); plans.append((time.perf_counter()-t)*1000); replans+=1
        active.append(len(costs))
        if trajectory[-1]==ego.goal_cell: break
        if len(path)<2: blocked_moves+=1; continue
        nxt=path[1]
        if world[nxt]!=0 or costs.get(nxt,0)>=float("inf"): blocked_moves+=1; path=[]; continue
        trajectory.append(nxt)
    completed=step if trajectory[-1]==ego.goal_cell else None
    clean_path=_astar(clean,ego.start_cell,ego.goal_cell); clean_len=max(0,len(clean_path)-1)
    metrics=compute_metrics(trajectory=trajectory,goal=ego.goal_cell,max_steps=s.max_steps,clean_path_length=clean_len,clean_time=clean_len,blocked_moves=blocked_moves,completed_step=completed,trust_truth=truth,trust=trust,threshold=float(s.trust.get("accept_threshold",.55)),replans=replans,update_ms=updates,plan_ms=plans,active_claims=active)
    trial_id=f"{s.scenario_id}__{method}__seed_{seed}__{request.ablation_overrides.get('ablation','full')}"; artifacts={}
    if request.output_dir:
        out=Path(request.output_dir); run=out/"runs"/trial_id; artifacts["trial_result"]=str(write_json(run/"trial_result.json",metrics)); row={"trial_id":trial_id,"scenario_id":s.scenario_id,"method_name":method,"ablation":request.ablation_overrides.get("ablation","full"),"seed":seed,"map_path":str(s.map_npy),"map_hash":s.map_hash,"claim_stream_hash":stream_hash(request.claim_stream_path) if request.claim_stream_path else None,**metrics}; append_csv(out/"raw"/"trials.csv",row)
    return TrialResult(trial_id,s.scenario_id,method,seed,metrics["mission_success"],metrics["timeout"],0,blocked_moves,completed,metrics,artifacts)
