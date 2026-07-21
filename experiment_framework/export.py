from pathlib import Path
import csv, json

def write_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str)); return path
def append_csv(path, row, key="trial_id"):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True); rows=[]
    if path.exists():
        with path.open(newline="") as f: rows=list(csv.DictReader(f))
    if key and key in row: rows=[x for x in rows if x.get(key)!=str(row[key])]
    rows.append({k: (json.dumps(v, sort_keys=True) if isinstance(v,(dict,list)) else v) for k,v in row.items()})
    fields=list(row) if not path.exists() else list(rows[0].keys())
    with path.open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
