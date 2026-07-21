# Reproducible experiments

The controlled experiment CLI records one deterministic claim stream and replays it across all mapping methods.

Install the local runtime dependencies:

```bash
python3 -m pip install numpy pytest matplotlib
```

Run the tests:

```bash
python3 -m pytest -q
```

Record and replay a trial:

```bash
python3 -m experiment_framework.cli record \
  --scenario scenarios/delayed_attack.yaml --seed 21 --output results/streams
python3 -m experiment_framework.cli run \
  --scenario scenarios/delayed_attack.yaml --method source_linked \
  --claim-stream results/streams/delayed_attack__seed_21.claims.jsonl \
  --output results --no-animation
```

Run a matched batch:

```bash
python3 -m experiment_framework.cli batch \
  --scenarios scenarios/clean.yaml scenarios/immediate_attack.yaml \
    scenarios/delayed_attack.yaml scenarios/temporary_obstacle.yaml scenarios/mixed.yaml \
  --methods hard_threshold soft_probabilistic time_decay trust_fused source_linked \
  --seeds 1:20 --output results --no-animation
python3 -m experiment_framework.cli summarize \
  --input results/raw/trials.csv --output results/processed
```

`results/streams` contains the shared JSONL inputs; `results/raw/trials.csv` contains one row per trial; and `results/processed` contains grouped statistics. Timing metrics are expected to vary slightly between repeated runs, while replayed claims and navigation metrics are deterministic.
