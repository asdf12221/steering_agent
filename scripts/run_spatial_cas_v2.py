"""CAS v2 on local multiple-choice spatial benchmarks."""
from functools import lru_cache
from io import BytesIO
import hashlib
import re
from zipfile import ZipFile

from PIL import Image
import pyarrow.parquet as pq
import torch

from cas_v2_utils import paired_stats
from run_counting_cas_v2 import main
from run_counting_full import FullRunner

MAX_EDGE = 384


def correct(text, row):
    text = str(text).strip()
    match = re.match(r"^(?:(?i:the\s+answer\s+is|answer:|option)\s*)?\(?([A-Z])\)?(?=$|[\s.:),\-])", text)
    return bool(match and match[1] == row["answer"])


def accuracy_pairs(rows, baseline, candidate, **kwargs):
    # For binary correctness against target 1, the v2 MRA slot equals exact accuracy.
    encoded = [{"answer": "1", "base": str(int(correct(row[baseline], row))),
                "variant": str(int(correct(row[candidate], row)))} for row in rows]
    return paired_stats(encoded, "base", "variant", **kwargs)


class ImageStore:
    def __init__(self):
        self.raw = {}
        self.archive = None

    @lru_cache(maxsize=128)
    def get(self, key):
        data = self.archive.read(key) if self.archive is not None else self.raw[key]
        with Image.open(BytesIO(data)) as im:
            image = im.convert("RGB")
            image.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
        return image


def load_spatial(dataset, root):
    store = ImageStore()
    rows = []
    if dataset == "3dsr":
        folder = root / "3DSRBench"
        source = folder / "3dsrbench_v1-00000-of-00001.parquet"
        store.archive = ZipFile(folder / "coco_images.zip")
        members = set(store.archive.namelist())
        for row in pq.read_table(source).to_pylist():
            if row["index"].endswith("-flip"):
                continue
            path = "coco_images/" + "/".join(row["image_url"].split("/")[-2:])
            if path not in members:
                raise FileNotFoundError(path)
            rows.append(dict(id=row["index"], question=row["question"], answer=row["answer"],
                             options={c: row[c] for c in "ABCD" if row.get(c)},
                             source_group=path, images=[path], task=row["category"]))
    else:
        source = root / "SpaceCast-Bench/data/test-00000-of-00001.parquet"
        cols = ["question_uid", "dataset", "scene_id", "level", "task", "question",
                "options", "option_labels", "answer", "multi_select", "images"]
        parents, first = {}, {}

        def find(x):
            while x in parents:
                x = parents[x]
            return x

        for batch in pq.ParquetFile(source).iter_batches(batch_size=8, columns=cols):
            for row in batch.to_pylist():
                if row["level"] not in ("L2", "L3") or row["multi_select"]:
                    continue
                group = f"{row['dataset']}/{row['scene_id']}"
                keys = []
                for item in row["images"]:
                    data = item["bytes"]
                    if not data:
                        raise ValueError(f"Missing embedded image for {row['question_uid']}")
                    key = hashlib.sha256(data).hexdigest()
                    store.raw.setdefault(key, data)
                    keys.append(key)
                    a, b = find(group), find(first.setdefault(key, group))
                    if a != b:
                        parents[b] = a
                if len(row["answer"]) != 1 or not keys or not row["scene_id"]:
                    raise ValueError(f"Invalid row {row['question_uid']}")
                rows.append(dict(id=row["question_uid"], question=row["question"], task=row["task"],
                                 level=row["level"], answer=row["answer"][0], images=keys,
                                 source_group=group,
                                 options=dict(zip(row["option_labels"], row["options"], strict=True))))
        for row in rows:
            row["source_group"] = find(row["source_group"])
    if any(row["answer"] not in row["options"] or len(row["options"]) < 2 for row in rows):
        raise ValueError("Invalid answer or choices")
    return rows, store, source, root


class SpatialRunner(FullRunner):
    def make_inputs(self, row, assistant_completion=None):
        content = [{"type": "image", "image": self.images.get(key)} for key in row["images"]]
        choices = "\n".join(f"{label}. {text}" for label, text in row["options"].items())
        content.append({"type": "text", "text": (
            f"{row['question']}\n\n{choices}\n\nAnswer with only the letter of the correct option."
        )})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt",
        )
        inputs.pop("token_type_ids", None)
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k,v in inputs.items()}


if __name__ == "__main__":
    main(datasets=("3dsr", "spacecast"), dataset_loader=load_spatial,
         runner_factory=SpatialRunner, score_pairs=accuracy_pairs, is_correct=correct,
         task_protocol={"choices_shown": True, "metric": "option accuracy",
                        "mra_fields": "identical to accuracy for binary correctness",
                        "max_image_edge": MAX_EDGE,
                        "3dsr_subset": "unflipped rows with local COCO images",
                        "spacecast_subset": "single-answer L2/L3 with embedded images"})
