import json
import numpy as np
import pytest
from experiment_framework.config import load_scenario
from experiment_framework.events import OccupancyClaim
from experiment_framework.claim_stream import write_claim_stream, read_claim_stream
from experiment_framework.metrics import compute_metrics

def tiny(tmp_path):
    grid=np.zeros((7,9),dtype=int); grid[3,1:8]=1; grid[3,4]=0
    mp=tmp_path/'map.npy'; np.save(mp,grid)
    p=tmp_path/'s.yaml'; p.write_text(json.dumps({'scenario_id':'tiny','map_npy':str(mp),'max_steps':30,'robots':[{'robot_id':0,'role':'ego','start_cell':[1,1],'goal_cell':[5,7]}]})); return p

def test_scenario_load_and_duplicate_validation(tmp_path):
    p=tiny(tmp_path); assert load_scenario(p).scenario_id=='tiny'
    raw=json.loads(p.read_text()); raw['robots'].append(raw['robots'][0]); p.write_text(json.dumps(raw))
    with pytest.raises(ValueError): load_scenario(p)

def test_claim_replay_identity(tmp_path):
    p=tmp_path/'claims.jsonl'; claims=[OccupancyClaim(2,(1,2),'blocked',.9,4,True,'x')]
    write_claim_stream(p,claims); assert read_claim_stream(p)==claims

def test_metrics_path_inflation():
    m=compute_metrics(trajectory=[(0,0),(0,1),(1,1)],goal=(1,1),max_steps=5,clean_path_length=2,clean_time=2,completed_step=2)
    assert m['path_length_inflation']==1.0 and m['mission_success']

def test_out_of_bounds_fails(tmp_path):
    p=tiny(tmp_path); raw=json.loads(p.read_text()); raw['robots'][0]['goal_cell']=[99,99]; p.write_text(json.dumps(raw))
    with pytest.raises(ValueError): load_scenario(p)
