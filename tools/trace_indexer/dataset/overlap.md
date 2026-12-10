> **Synthetic smoke data — not a reference capture.** Numbers below
> describe the generator in `make_synthetic_dataset.py`, not a model.

# Indexer selection overlap

- Entries: 3, records: 1296, layers: [3, 7, 11]
- Geometry: 4 tokens/indexer block, top 512, 64 tokens/physical block

## Decode lag-1 (previous-step prediction)

Fraction of step t+1's set already selected at step t (`recall_next`), by granularity. 1.0 means the next step needs no cold fetch at all under previous-step prediction.

| granularity | pairs | recall_next mean | median | p05 | jaccard mean | delta_new mean | delta_dropped mean |
|---|---|---|---|---|---|---|---|
| attended | 423 | 0.8977 | 0.9000 | 0.7861 | 0.8145 | 1.96 | 1.95 |
| blocks | 423 | 0.9033 | 0.9000 | 0.7789 | 0.8231 | 1.75 | 1.75 |
| physical | 423 | 0.9929 | 1.0000 | 1.0000 | 0.9929 | 0.02 | 0.00 |

## By workload (decode lag-1, attended)

| suite | pairs | recall_next mean | median | p05 | delta_new mean |
|---|---|---|---|---|---|
| agent_conversation | 141 | 0.9029 | 0.9000 | 0.7895 | 1.87 |
| code | 141 | 0.8963 | 0.8947 | 0.8000 | 1.98 |
| reasoning | 141 | 0.8939 | 0.8947 | 0.7778 | 2.02 |

## By layer (decode lag-1, attended)

| layer | pairs | recall_next mean | median | p05 | delta_new mean |
|---|---|---|---|---|---|
| 3 | 141 | 0.8973 | 0.8947 | 0.8000 | 1.96 |
| 7 | 141 | 0.8987 | 0.9000 | 0.7895 | 1.95 |
| 11 | 141 | 0.8970 | 0.8947 | 0.7778 | 1.95 |
