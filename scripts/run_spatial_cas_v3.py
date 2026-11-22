"""CAS v3 on local multiple-choice spatial benchmarks."""
from run_cas_v3 import main
from run_spatial_cas_v2 import (
    MAX_EDGE, SpatialRunner, accuracy_pairs, correct, load_spatial,
)

if __name__ == "__main__":
    main(
        datasets=("3dsr", "spacecast"),
        dataset_loader=load_spatial,
        runner_factory=SpatialRunner,
        score_pairs=accuracy_pairs,
        is_correct=correct,
        task_protocol={
            "choices_shown": True,
            "metric": "option accuracy",
            "max_image_edge": MAX_EDGE,
            "3dsr_subset": "unflipped rows with local COCO images",
            "spacecast_subset": "single-answer L2/L3 with embedded images",
        },
    )
