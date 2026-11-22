"""CAS v3 on FlowBench, CV-Bench depth/distance and MMSI-Bench."""
from run_cas_v3 import main
from run_spatial_cas_v2 import MAX_EDGE, accuracy_pairs, correct
from run_transfer_cas_v2 import TASKS, TransferRunner, load_transfer, split_transfer

if __name__ == "__main__":
    main(
        datasets=tuple(TASKS),
        dataset_loader=load_transfer,
        splitter=split_transfer,
        runner_factory=TransferRunner,
        score_pairs=accuracy_pairs,
        is_correct=correct,
        task_protocol={
            "choices_shown": True,
            "metric": "option accuracy",
            "max_image_edge": MAX_EDGE,
            "max_new_tokens": 4,
            "flow": "motion prompt + image_before only; official test remains held out",
            "cv": "group by source scene and exact image bytes",
            "mmsi": "all task types; connected components of identical image bytes",
        },
    )
