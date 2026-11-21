# Full GPU counting evaluation

Each dataset used 50 questions to construct directions and 100 questions to
select the layer and strength. Every remaining labeled counting question
was used for paired evaluation. All questions from the same scene or source
image were assigned to one split. No answer choices were shown.

| Dataset | Held-out | Exact match (baseline → agent) | MRA (baseline → agent) |
|---|---:|---:|---:|
| VSI-Bench Object Counting | 415 | 22.41% → 22.41% | 30.24% → 30.24% |
| CV-Bench 2D Count | 638 | 70.06% → 69.75% | 75.25% → 74.91% |
| Pooled | 1,053 | 51.28% → 51.09% | 57.51% → 57.30% |

VSI-Bench tied the validation baseline at 37.9% MRA and used the original
model for held-out inference. CV-Bench selected layer 24 at strength 0.4:
validation MRA rose from 65.2% to 65.8%, but the agent got two fewer
held-out questions correct. The counting subsets were used for adaptation
and evaluation, so these are not official leaderboard scores.

See [summary.json](summary.json), [VSI-Bench predictions](vsi/heldout.jsonl),
and [CV-Bench predictions](cv/heldout.jsonl). Each dataset folder also
contains the split, protocol, fitted directions, and validation decisions.
