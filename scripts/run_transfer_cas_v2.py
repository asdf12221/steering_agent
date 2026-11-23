"""Evaluate CAS v2 on locally available visual reasoning tasks."""
import hashlib
import re

import pyarrow.parquet as pq
import torch

from run_counting_cas_v2 import main
from run_counting_full import split
from run_spatial_cas_v2 import ImageStore, MAX_EDGE, SpatialRunner, accuracy_pairs, correct

CAMPAIGN = "transfer-cas-v2-20261122"
TASKS = {
    "flow": ("FlowBench: motion prediction", 483),
    "depth": ("CV-Bench: relative depth", 450),
    "distance": ("CV-Bench: relative distance", 450),
    "mmsi": ("MMSI-Bench: multiview reasoning", 850),
}


def records(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=columns):
        yield from batch.to_pylist()


def load_transfer(dataset, root):
    rows, store, parents, owners = [], ImageStore(), {}, {}

    def find(group):
        while group in parents:
            group = parents[group]
        return group

    def add(row_id, task, group, prompt, answer, images, labels, **metadata):
        answer = answer.strip().strip("()")
        if answer not in labels or not images or not prompt:
            raise ValueError(f"Invalid label, image list or prompt: {row_id}")
        keys = []
        for data in images:
            if not data:
                raise ValueError(f"Missing image: {row_id}")
            key = hashlib.sha256(data).hexdigest()
            store.raw.setdefault(key, data)
            keys.append(key)
            a, b = find(group), find(owners.setdefault(key, group))
            if a != b:
                parents[b] = a
        rows.append(dict(id=str(row_id), task=task, source_group=group, question=prompt,
                         answer=answer, images=keys, **metadata))

    if dataset == "flow":
        source = root / "FlowBench/real_colour_som_left_right"
        for partition in ("train", "test"):
            for row in records(source / f"{partition}.parquet", [
                "id", "sample_id", "source_subset", "category", "prompt",
                "answer", "n_choices", "image_before",
            ]):
                if not row["sample_id"] or not row["source_subset"] or row["n_choices"] != 2:
                    raise ValueError(f"Unexpected FlowBench row {row['id']}")
                group = f"{row['source_subset']}/{row['sample_id']}"
                add(row["id"], row["category"], group, row["prompt"], row["answer"],
                    [row["image_before"]["bytes"]], "AB", official_split=partition)
    elif dataset in ("depth", "distance"):
        source = root / "CV-Bench/test_3d.parquet"
        for row in records(source, ["idx", "task", "prompt", "answer", "choices",
                                    "source_filename", "source_dataset", "image"]):
            if row["task"].lower() != dataset:
                continue
            filename = row["source_filename"]
            if filename.startswith("hypersim/"):
                scene = filename.split("/")[1]
            elif filename.startswith("SUNRGBD/") and "/image/" in filename:
                scene = filename.split("/image/")[0].rstrip("/")
            elif filename.startswith("nuScenes/") and "__" in filename:
                scene = filename.rsplit("/", 1)[1].split("__")[0]
            else:
                raise ValueError(f"Unhandled scene path: {filename}")
            group = f"{row['source_dataset']}/{scene}"
            add(row["idx"], row["task"], group, row["prompt"], row["answer"],
                [row["image"]["bytes"]], "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(row["choices"])])
    else:
        source = root / "MMSI-Bench/MMSI_Bench.parquet"
        for row in records(source, ["id", "question_type", "question", "answer", "images"]):
            if not re.search(r"\bOptions:", row["question"], re.IGNORECASE):
                raise ValueError(f"Missing options: {row['id']}")
            add(row["id"], row["question_type"], f"question/{row['id']}", row["question"],
                row["answer"], row["images"], "ABCD")

    for row in rows:
        row["source_group"] = find(row["source_group"])
    if len(rows) != TASKS[dataset][1] + 150 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"Unexpected size or duplicate IDs for {dataset}: {len(rows)}")
    return rows, store, source, root


def split_transfer(rows, seed):
    if "official_split" not in rows[0]:
        return split(rows, seed)
    locked_groups = {r["source_group"] for r in rows if r["official_split"] == "test"}
    available = [r for r in rows if r["source_group"] not in locked_groups]
    parts = split(available, seed)
    parts["heldout"].extend(r for r in rows if r["source_group"] in locked_groups)
    return parts


class TransferRunner(SpatialRunner):
    def make_inputs(self, row, assistant_completion=None):
        content = [{"type": "image", "image": self.images.get(key)} for key in row["images"]]
        content.append({"type": "text", "text":
                        row["question"] + "\n\nAnswer with only the letter of the correct option."})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )
        inputs.pop("token_type_ids", None)
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}


if __name__ == "__main__":
    main(datasets=tuple(TASKS), dataset_loader=load_transfer, splitter=split_transfer,
         runner_factory=TransferRunner, score_pairs=accuracy_pairs, is_correct=correct,
         task_protocol={"choices_shown": True, "metric": "option accuracy",
                        "mra_fields": "identical to accuracy for binary correctness",
                        "max_image_edge": MAX_EDGE, "max_new_tokens": 4,
                        "flow": "motion prompt + image_before only; all test-connected groups held out",
                        "cv": "group by source scene and exact image bytes",
                        "mmsi": "all task types; connected components of identical image bytes"})
