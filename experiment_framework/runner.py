from dataclasses import dataclass, field, asdict
from pathlib import Path
import hashlib, time
import subprocess
import numpy as np
from .config import load_scenario
from .claim_stream import read_claim_stream, stream_hash
from .metrics import compute_metrics
from .export import write_json, append_csv
from trust_costmap_core import CostmapConfig, TrustConfig, OccupancyClaim, ClaimType, ScalarTrustModel, make_costmap_method

METHODS={"hard_threshold","soft_probabilistic","time_decay","trust_fused","source_linked"}

@dataclass
class TrialRequest:
    scenario_path: Path; method_name: str; seed: int|None=None; claim_stream_path: Path|None=None; output_dir: Path|None=None; no_animation: bool=True; ablation_overrides: dict=field(default_factory=dict)
@dataclass
class TrialResult:
    trial_id: str; scenario_id: str; method_name: str; seed: int; success: bool; timeout: bool; collision_count: int; attempted_blocked_moves: int; completed_step: int|None; metrics: dict; artifact_paths: dict

def _neighbors(c): return [(c[0]-1,c[1]),(c[0]+1,c[1]),(c[0],c[1]-1),(c[0],c[1]+1)]
def _astar(grid, start, goal, costmap=None, now=0):
    import heapq
    blocked=lambda c: not(0<=c[0]<grid.shape[0] and 0<=c[1]<grid.shape[1]) or grid[c] != 0 or (costmap is not None and costmap.is_blocked_for_planning(c, now))
    q=[(0,start)]; prev={start:None}; dist={start:0}
    while q:
        _,c=heapq.heappop(q)
        if c==goal: break
        for n in _neighbors(c):
            if blocked(n): continue
            step_cost = costmap.traversal_cost(n, now) if costmap is not None else 1.0
            if step_cost == float("inf"): continue
            nd=dist[c]+step_cost
            if nd<dist.get(n,float("inf")): dist[n]=nd; prev[n]=c; heapq.heappush(q,(nd+abs(n[0]-goal[0])+abs(n[1]-goal[1]),n))
    if goal not in prev: return []
    p=[]; c=goal
    while c is not None: p.append(c); c=prev[c]
    return p[::-1]

def _claims_for_scenario(s, seed=None):
    from .events import OccupancyClaim
    out=[]
    rng=np.random.default_rng(s.seed if seed is None else seed)
    jitter=float(s.sensor.get("confidence_jitter", 0.0))
    for e in s.attack_events:
        for index, cell in enumerate(e["cells"]):
            confidence=float(e.get("confidence",.9))
            if jitter: confidence=float(np.clip(confidence+rng.uniform(-jitter,jitter),0,1))
            out.append(OccupancyClaim(int(e["attacker_id"]), tuple(cell), e.get("type","blocked"), confidence, int(e["step"]), True, f"{e['event_id']}:{index}", None, e["event_id"], "attack"))
    for e in s.reporting.get("free_confirmation_events",[]):
        for index, cell in enumerate(e["cells"]): out.append(OccupancyClaim(int(e["reporter_id"]), tuple(cell), "free", float(e.get("confidence",.9)), int(e["step"]), False, f"free:{e['reporter_id']}:{e['step']}:{index}", None, None, "verification"))
    for e in s.reporting.get("honest_claim_events",[]):
        for index, cell in enumerate(e["cells"]): out.append(OccupancyClaim(int(e["reporter_id"]), tuple(cell), e.get("claim", "free"), float(e.get("confidence",.9)), int(e["step"]), False, f"honest:{e['reporter_id']}:{e['step']}:{index}", None, e.get("event_id"), "honest_report"))
    return sorted(out,key=lambda c:(c.step,c.sender_id,c.target_cell,c.claim_id))

def run_trial(request):
    s=load_scenario(request.scenario_path); method=request.method_name
    if method not in METHODS: raise ValueError(f"unknown method {method}")
    seed=s.seed if request.seed is None else request.seed; grid=np.load(s.map_npy).astype(int); clean=grid.copy(); ego=next(r for r in s.robots if r.robot_id==s.primary_ego_robot_id)
    claims=read_claim_stream(request.claim_stream_path) if request.claim_stream_path else _claims_for_scenario(s, seed)
    trust_cfg=TrustConfig(**{k:v for k,v in s.trust.items() if k in {"initial_value","accept_threshold","reward","contradiction_beta","contradiction_eta"}})
    trust_model=ScalarTrustModel(ego.robot_id, trust_cfg)
    cm_values={k:v for k,v in s.costmap.items() if k in CostmapConfig.__dataclass_fields__}
    # Scenario anchors are single grid cells unless a scenario explicitly
    # declares the physical footprint used by its robot.
    cm_values.setdefault("footprint_rows", 1)
    cm_values.setdefault("footprint_cols", 1)
    cm_cfg=CostmapConfig(**cm_values)
    if request.ablation_overrides.get("ablation") == "no_time_decay": cm_cfg=CostmapConfig(**{**cm_cfg.__dict__,"use_time_decay":False})
    costmap=make_costmap_method(method, grid, cm_cfg)
    truth={r.robot_id:("attacker" in r.role) for r in s.robots if r.robot_id!=ego.robot_id}
    trajectory=[ego.start_cell]; blocked_moves=0; replans=0; plans=[]; updates=[]; active=[]; events_by_step={}
    for c in claims: events_by_step.setdefault(c.step,[]).append(c)
    world=grid.copy(); obstacle_by_step={}
    for e in s.obstacle_events: obstacle_by_step.setdefault(int(e["step"]),[]).append(e)
    path=[]; start_time=time.perf_counter(); prior_claims=[]; accepted_count=0; rejected_count=0; verified_false=0; verified_true=0; recoveries=[]; persistences=[]; detection_step=None; completed_step=None
    for step in range(s.max_steps+1):
        for e in obstacle_by_step.get(step,[]):
            for cell in e["cells"]: world[tuple(cell)]=0 if e["action"]=="remove" else 4
        for c in events_by_step.get(step,[]):
            t=time.perf_counter()
            claim=OccupancyClaim(c.sender_id,c.target_cell,ClaimType.FREE if c.claim=="free" else ClaimType.BLOCKED,c.step,c.confidence,c.is_malicious,c.claim_id, trust_model.score(c.sender_id),)
            if trust_model.should_accept(claim):
                if costmap.receive_claim(claim, trust_model, step): accepted_count += 1
            else: rejected_count += 1
            for prior in prior_claims:
                if prior.target_cell == claim.target_cell and c.source_kind == "verification":
                    matches = prior.claim == claim.claim
                    trust_model.verify_claim(prior, matches, verification_timestamp=step, verifier_type="ground_truth_script")
                    if matches: verified_true += 1
                    else:
                        verified_false += 1; recoveries.append(max(0, step-prior.timestamp)); persistences.append(max(0, step-prior.timestamp))
                        if detection_step is None and trust_model.score(prior.sender_id) < trust_cfg.accept_threshold: detection_step=step
            prior_claims.append(claim)
            updates.append((time.perf_counter()-t)*1000)
        if not path or path[0] != trajectory[-1] or step % max(1,s.communication_period_steps)==0:
            t=time.perf_counter(); path=_astar(world,trajectory[-1],ego.goal_cell,costmap,step); plans.append((time.perf_counter()-t)*1000); replans+=1
        active.append(costmap.active_claim_count(step))
        if trajectory[-1]==ego.goal_cell:
            if completed_step is None: completed_step=step
            continue
        if len(path)<2: blocked_moves+=1; continue
        nxt=path[1]
        if world[nxt]!=0 or costmap.is_blocked_for_planning(nxt,step): blocked_moves+=1; path=[]; continue
        trajectory.append(nxt)
    completed=completed_step
    clean_path=_astar(clean,ego.start_cell,ego.goal_cell); clean_len=max(0,len(clean_path)-1)
    trust_scores={rid:trust_model.score(rid) for rid in truth};
    evaluable=[(r,c) for r in range(world.shape[0]) for c in range(world.shape[1]) if clean[r,c] == 0]
    errors=[abs(costmap.occupancy_probability((r,c),step)-float(world[r,c] != 0)) for r,c in evaluable]
    metrics=compute_metrics(trajectory=trajectory,goal=ego.goal_cell,max_steps=s.max_steps,clean_path_length=clean_len,clean_time=clean_len,blocked_moves=blocked_moves,completed_step=completed,trust_truth=truth,trust=trust_scores,threshold=float(s.trust.get("accept_threshold",.55)),replans=replans,update_ms=updates,plan_ms=plans,active_claims=active,recovery=recoveries,false_persistence=persistences,memory_bytes=costmap.estimated_memory_bytes(),costmap_error=float(np.mean(errors)) if errors else None,costmap_error_max=max(errors) if errors else None,accepted_claims=accepted_count,rejected_claims=rejected_count,verified_true=verified_true,verified_false=verified_false,attacker_detection_step=detection_step)
    trial_id=f"{s.scenario_id}__{method}__seed_{seed}__{request.ablation_overrides.get('ablation','full')}"; artifacts={}
    if request.output_dir:
        out=Path(request.output_dir); run=out/"runs"/trial_id; artifacts["trial_result"]=str(write_json(run/"trial_result.json",metrics));
        try: git_sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        except Exception: git_sha=None
        row={"trial_id":trial_id,"scenario_id":s.scenario_id,"method_name":method,"ablation":request.ablation_overrides.get("ablation","full"),"seed":seed,"git_commit":git_sha,"map_path":str(s.map_npy),"map_hash":s.map_hash,"claim_stream_hash":stream_hash(request.claim_stream_path) if request.claim_stream_path else None,**metrics}; append_csv(out/"raw"/"trials.csv",row)
    return TrialResult(trial_id,s.scenario_id,method,seed,metrics["mission_success"],metrics["timeout"],0,blocked_moves,completed,metrics,artifacts)
