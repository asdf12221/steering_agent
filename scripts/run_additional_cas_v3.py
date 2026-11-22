"""CAS v3 on SSI-Bench, MMVP, PerceptionBench and MultihopSpatial."""
import sys

from run_cas_v3 import main
from run_additional_cas_v2 import (
    MAX_EDGE, SSI_TEMPLATES, TASKS, Runner, correct, load_dataset, score_pairs,
)

if __name__ == "__main__":
    index = sys.argv.index("--dataset") if "--dataset" in sys.argv else None
    ssi = index is not None and sys.argv[index + 1:index + 2] == ["ssi"]
    limit = 24 if ssi else 4
    main(
        datasets=tuple(TASKS),
        dataset_loader=load_dataset,
        runner_factory=Runner,
        score_pairs=score_pairs,
        is_correct=correct,
        generation_limit=limit,
        task_protocol={
            "choices_shown": not ssi,
            "metric": "exact permutation" if ssi else "option accuracy",
            "max_image_edge": MAX_EDGE,
            "max_new_tokens": limit,
            "grouping": "source item or MMVP pair, merged on exact shared image bytes",
            "ssi_templates": str(SSI_TEMPLATES) if ssi else None,
        },
    )
