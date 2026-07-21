from pathlib import Path
import hashlib, json
from .events import OccupancyClaim

def write_claim_stream(path, claims, metadata=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for i, c in enumerate(claims):
            f.write(json.dumps({"sequence": i, "step": c.step, "sender_id": c.sender_id, "target_cell": list(c.target_cell), "claim": c.claim, "confidence": c.confidence, "is_malicious": c.is_malicious, "claim_id": c.claim_id or f"claim:{i}", "event_id": c.event_id, "source_kind": c.source_kind, "recipients": list(c.recipients) if c.recipients is not None else None}, sort_keys=True) + "\n")
    if metadata is not None:
        Path(str(path) + ".metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    return path

def read_claim_stream(path):
    out=[]
    for line in Path(path).read_text().splitlines():
        if line.strip():
            x=json.loads(line); out.append(OccupancyClaim(int(x["sender_id"]), tuple(x["target_cell"]), x["claim"], float(x["confidence"]), int(x["step"]), bool(x.get("is_malicious",False)), x.get("claim_id", ""), tuple(x["recipients"]) if x.get("recipients") is not None else None, x.get("event_id"), x.get("source_kind", "scripted_claim")))
    return out

def stream_hash(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
