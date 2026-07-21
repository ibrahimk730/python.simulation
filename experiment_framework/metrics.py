from statistics import mean, median

def path_length(trajectory): return sum(abs(a[0]-b[0])+abs(a[1]-b[1]) for a,b in zip(trajectory, trajectory[1:]))
def ratio(a,b): return None if b in (None,0) else a/b
def trust_scores(reporter_truth, trust, threshold=.55):
    labels=[bool(v) for v in reporter_truth.values()]; pred=[float(trust.get(k,1)) < threshold for k in reporter_truth]
    tp=sum(p and y for p,y in zip(pred,labels)); fp=sum(p and not y for p,y in zip(pred,labels)); fn=sum(not p and y for p,y in zip(pred,labels))
    precision=tp/(tp+fp) if tp+fp else 0.; recall=tp/(tp+fn) if tp+fn else 0.; f1=2*precision*recall/(precision+recall) if precision+recall else 0.
    return precision, recall, f1

def compute_metrics(*, trajectory, goal, max_steps, clean_path_length, clean_time, blocked_moves=0, collisions=0, completed_step=None, trust_truth=None, trust=None, threshold=.55, replans=0, replan_reasons=None, update_ms=(), plan_ms=(), active_claims=(), false_persistence=(), recovery=()):
    success=bool(trajectory and trajectory[-1] == tuple(goal)); step=completed_step if completed_step is not None else None
    p,r,f=trust_scores(trust_truth or {}, trust or {}, threshold)
    return {"mission_success":success,"timeout":not success,"collision_count":collisions,"attempted_blocked_moves":blocked_moves,"executed_path_length":path_length(trajectory),"clean_shortest_path_length":clean_path_length,"path_length_inflation":ratio(path_length(trajectory),clean_path_length),"travel_time_steps":None if step is None else step,"clean_travel_time_steps":clean_time,"travel_time_inflation":ratio(step,clean_time) if step is not None else None,"trust_precision":p,"trust_recall":r,"trust_f1":f,"false_trust_penalty_mean":None,"recovery_time_mean":mean(recovery) if recovery else None,"recovery_time_median":median(recovery) if recovery else None,"false_blockage_persistence_mean":mean(false_persistence) if false_persistence else None,"replan_count":replans,"replan_count_by_reason":replan_reasons or {},"mean_update_compute_time_ms":mean(update_ms) if update_ms else 0.,"mean_plan_compute_time_ms":mean(plan_ms) if plan_ms else 0.,"active_claim_count_peak":max(active_claims) if active_claims else 0,"active_claim_count_mean":mean(active_claims) if active_claims else 0.}
