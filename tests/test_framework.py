import json
import numpy as np
import pytest
from experiment_framework.config import load_scenario
from experiment_framework.events import OccupancyClaim as StreamClaim
from experiment_framework.claim_stream import write_claim_stream, read_claim_stream
from experiment_framework.metrics import compute_metrics
from trust_costmap_core import CostmapConfig, ClaimType, ScalarTrustModel, make_costmap_method, OccupancyClaim as CoreClaim

def tiny(tmp_path):
    grid=np.zeros((7,9),dtype=int); grid[3,1:8]=1; grid[3,4]=0
    mp=tmp_path/'map.npy'; np.save(mp,grid)
    p=tmp_path/'s.yaml'; p.write_text(json.dumps({'scenario_id':'tiny','map_npy':str(mp),'max_steps':30,'robots':[{'robot_id':0,'role':'ego','start_cell':[1,1],'goal_cell':[5,7]}]})); return p

def test_scenario_load_and_duplicate_validation(tmp_path):
    p=tiny(tmp_path); assert load_scenario(p).scenario_id=='tiny'
    raw=json.loads(p.read_text()); raw['robots'].append(raw['robots'][0]); p.write_text(json.dumps(raw))
    with pytest.raises(ValueError): load_scenario(p)

def test_claim_replay_identity(tmp_path):
    p=tmp_path/'claims.jsonl'; claims=[StreamClaim(2,(1,2),'blocked',.9,4,True,'x')]
    write_claim_stream(p,claims); assert read_claim_stream(p)==claims

def test_metrics_path_inflation():
    m=compute_metrics(trajectory=[(0,0),(0,1),(1,1)],goal=(1,1),max_steps=5,clean_path_length=2,clean_time=2,completed_step=2)
    assert m['path_length_inflation']==1.0 and m['mission_success']

def test_out_of_bounds_fails(tmp_path):
    p=tiny(tmp_path); raw=json.loads(p.read_text()); raw['robots'][0]['goal_cell']=[99,99]; p.write_text(json.dumps(raw))
    with pytest.raises(ValueError): load_scenario(p)

def test_multicell_claims_and_seed_variation(tmp_path):
    p=tiny(tmp_path); raw=json.loads(p.read_text()); raw['sensor']={'confidence_jitter':0.1}; raw['robots'].append({'robot_id':1,'role':'immediate_attacker','start_cell':[1,2],'goal_cell':[1,2]}); raw['attack_events']=[{'event_id':'rect','attacker_id':1,'step':2,'type':'blocked','cells':[[2,2],[2,3],[2,4]],'confidence':.8}]; p.write_text(json.dumps(raw))
    from experiment_framework.runner import _claims_for_scenario
    a=_claims_for_scenario(load_scenario(p),1); b=_claims_for_scenario(load_scenario(p),2)
    assert len(a)==3 and len({x.claim_id for x in a})==3 and [x.confidence for x in a] != [x.confidence for x in b]

def test_costmap_ablations_are_real():
    grid=np.zeros((5,5),dtype=int); trust=ScalarTrustModel(0); claim=CoreClaim(1,(2,2),ClaimType.BLOCKED,0,.9)
    source=make_costmap_method('source_linked',grid,CostmapConfig(footprint_rows=1,footprint_cols=1)); frozen=make_costmap_method('source_linked_report_time_trust',grid,CostmapConfig(footprint_rows=1,footprint_cols=1))
    source.receive_claim(claim,trust,0); frozen.receive_claim(claim,trust,0); before=source.occupancy_probability((2,2),10); trust.values[1]=0.1; after=source.occupancy_probability((2,2),10)
    assert after < before and frozen.occupancy_probability((2,2),10) != after
