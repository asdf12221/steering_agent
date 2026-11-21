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

## Paired uncertainty analysis

A paired bootstrap analysis of the saved held-out predictions (20,000
resamples, 95% percentile intervals) gives:

| Dataset | Δ MRA | 95% CI for Δ MRA | Δ exact match | 95% CI for Δ exact | McNemar p |
|---|---:|---:|---:|---:|---:|
| VSI-Bench | 0.00 pp | [0.00, 0.00] pp | 0.00 pp | [0.00, 0.00] pp | 1.000 |
| CV-Bench | −0.34 pp | [−0.92, +0.14] pp | −0.31 pp | [−0.94, +0.31] pp | 0.625 |

On CV-Bench, only six predictions changed: three correct-to-wrong and one
wrong-to-correct transition (two other output changes did not alter exact
correctness). The one-item validation gain therefore did not provide
convincing evidence of a real improvement. VSI-Bench had no changed held-out
predictions because its validation gate was not passed.

## Count difficulty breakdown

The held-out baseline accuracy drops sharply as the target count increases:

| Dataset | 1–2 objects | 3–4 objects | 5+ objects |
|---|---:|---:|---:|
| VSI-Bench | 42.1% (91/216) | 1.6% (2/123) | 0.0% (0/76) |
| CV-Bench | 77.6% (398/513) | 52.4% (44/84) | 10.0% (4/40) |

This suggests that counting difficulty is not uniform. In particular,
VSI-Bench's high-count regime is a much harder failure mode than low-count
recognition. A single global steering vector is unlikely to address all
count ranges equally well.

## Interpretation and next experiment

The current v1 method contrasts the final hidden states of a ground-truth
numeric completion and a baseline/foil numeric completion. For counting,
this can encode the answer numeral itself rather than the visual reasoning
state. It also uses one fixed task-level vector, so it cannot decide which
individual inputs benefit from intervention.

The next experiment is scripts/run_counting_cas_v2.py. It captures the
last user-prompt token **before answer generation**, labels each fit example
by baseline exact correctness, fits a small dual-ridge correctness probe,
and uses its score to gate a normalized correctness direction per input.
The probe must pass leave-one-out AUC screening; policy selection requires a
Bonferroni-adjusted paired-bootstrap lower confidence bound above zero and
at least a 1 pp validation MRA gain. This is a new hypothesis to test, not a
claim that v2 already improves accuracy.

## Reproducible analysis

Run paired confidence intervals and count-band breakdowns on the saved
predictions without loading the model:

    python scripts/analyze_counting_results.py results/counting-full-gpu-20261122

## Next GPU experiment

Run v2 into new output directories so v1 artifacts remain unchanged:

    MODEL=/path/to/Qwen3-VL-4B-Instruct
    DATA_ROOT=/path/to/datasets

    python scripts/run_counting_cas_v2.py \
      --dataset vsi --data-root "$DATA_ROOT" --model "$MODEL" \
      --out results/counting-cas-v2-20261122/vsi

    python scripts/run_counting_cas_v2.py \
      --dataset cv --data-root "$DATA_ROOT" --model "$MODEL" \
      --out results/counting-cas-v2-20261122/cv

See summary.json, the VSI-Bench predictions, and the CV-Bench predictions.
Each dataset folder also contains the split, protocol, fitted probes,
validation decisions, and held-out paired predictions.
