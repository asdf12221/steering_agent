"""CAS v2 evaluation on four new, locally available task pools."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import re
import runpy
import sys

import torch

from cas_v2_utils import paired_stats
from run_counting_cas_v2 import main
from run_spatial_cas_v2 import ImageStore, MAX_EDGE, SpatialRunner, correct as option_correct
from run_transfer_cas_v2 import records

TASKS = {
    "ssi": ("SSI-Bench: structure ordering", 1000),
    "mmvp": ("MMVP: fine visual distinctions", 300),
    "perception": ("PerceptionBench: explicit multiple choice", 1309),
    "multihop": ("MultihopSpatial: 3-hop option accuracy", 1500),
}
IMAGE_SLOT = re.compile(r"<\|image_(\d+)\|>")
OPTION_LINES = re.compile(r"(?m)^\s*([A-F])[.):]")
SSI_TEMPLATES = Path("/home/jingyue/icml2027/third_party/SSI-Bench/vlmeval/dataset/ssi_bench_assets/prompts.py")


def jsonlines(path):
    with path.open() as f:
        yield from map(json.loads, f)


def permutation(text, n):
    for span in reversed(re.findall(r"\[[^\[\]\n]*\]", str(text))):
        try:
            values = ast.literal_eval(span)
        except (ValueError, SyntaxError):
            continue
        if (isinstance(values, list) and len(values) == n
                and all(type(v) is int for v in values) and sorted(values) == list(range(1,n+1))):
            return values
    return None


def correct(text, row):
    if row["format"] == "permutation":
        return permutation(text, len(row["answer"])) == row["answer"]
    return option_correct(str(text).upper(), row)


def score_pairs(rows, baseline, candidate, **kwargs):
    return paired_stats([{"answer":"1", "base":str(int(correct(r[baseline],r))),
                          "variant":str(int(correct(r[candidate],r)))} for r in rows],
                        "base", "variant", **kwargs)


def load_dataset(dataset, root):
    rows, store, parents, owners = [], ImageStore(), {}, {}

    def find(g):
        while g in parents:
            g = parents[g]
        return g

    def add(i, prompt, answer, images, group=None, task=None, **metadata):
        keys = []
        group = str(i) if group is None else str(group)
        for data in images:
            if not data:
                raise ValueError(f"Missing image for {i}")
            digest = hashlib.sha256(data).hexdigest()
            store.raw.setdefault(digest, data)
            keys.append(digest)
            a, b = find(group), find(owners.setdefault(digest, group))
            if a != b:
                parents[b] = a
        if not keys or not prompt:
            raise ValueError(f"Missing inputs for {i}")
        fmt = "permutation" if dataset == "ssi" else "option"
        rows.append(dict(id=str(i), question=prompt, answer=answer, source_group=group,
                         images=keys, format=fmt, task=task or dataset, **metadata))

    if dataset == "ssi":
        source = root / "SSI-Bench/SSI_Bench.parquet"
        templates = runpy.run_path(str(SSI_TEMPLATES))
        for r in records(source, ["index","image","question","answer","annotation_color","task"]):
            n = len(ast.literal_eval(r["answer"]))
            answer = permutation(r["answer"], n)
            if answer is None or n not in (3,4):
                raise ValueError(r["index"])
            prompt = templates[r["question"]].format(color=r["annotation_color"] or "cyan")
            add(r["index"],prompt,answer,[x["bytes"] for x in r["image"]],task=r["task"])
    elif dataset == "mmvp":
        source = root / "MMVP/evaluation.jsonl"
        data = list(jsonlines(source))
        for a,b in zip(data[::2],data[1::2],strict=True):
            i = a["Index"]
            assert i % 2 == 1 and b["Index"] == i+1
            assert a["Question"] == b["Question"] and a["Options"] == b["Options"]
            assert {a["Correct Answer"].lower(),b["Correct Answer"].lower()} == {"(a)","(b)"}
            for r in (a,b):
                image = source.parent / "MMVP Images" / f"{r['Index']}.jpg"
                add(r["Index"], r["Question"]+"\n"+r["Options"], r["Correct Answer"].strip("()").upper(),
                    [image.read_bytes()], group=f"pair/{i}", pair=str(i))
    elif dataset == "perception":
        source = root / "PerceptionBench/PerceptionBench.jsonl"
        for r in jsonlines(source):
            prompt, answer = r["problem"], str(r["answer"]).strip().upper()
            options = OPTION_LINES.findall(prompt)
            if (len(options) < 2 or options != list("ABCDEF"[:len(options)]) or answer not in options):
                continue
            slots = [int(x) for x in IMAGE_SLOT.findall(prompt)]
            if slots != list(range(1,len(r["image"])+1)):
                raise ValueError(f"Unexpected image slot order: {r['index']}")
            imgs = [base64.b64decode(x.split(",",1)[1],validate=True) for x in r["image"]]
            add(r["index"],prompt,answer,imgs,inline_images=True)
    elif dataset == "multihop":
        source = root / "MultihopSpatial/parquet/test-00000-of-00001.parquet"
        for r in records(source,["id","question","answer","image","view","hop"]):
            if r["hop"] != "3hop":
                continue
            prompt, n = re.subn(r"\s*And provide the bounding box coordinate of the region related to your answer\.\s*$","",r["question"])
            match = re.match(r"\(([a-d])\)\s",r["answer"])
            if n!=1 or match is None or set(re.findall(r"\(([a-d])\)", prompt)) != set("abcd"):
                raise ValueError(r["id"])
            item = r["image"]
            add(r["id"],prompt.replace("<choice>","\n").replace("</choice>","").strip(),
                match[1].upper(),[item["bytes"]],group=item["path"] or None,task=r["view"])
    else:
        raise ValueError(dataset)
    for row in rows:
        row["source_group"] = find(row["source_group"])
    expected = TASKS[dataset][1]
    if (expected and len(rows)!=expected) or len({r["id"] for r in rows})!=len(rows):
        raise ValueError(f"Unexpected dataset size: {dataset}, {len(rows)}")
    return rows, store, source, root


class Runner(SpatialRunner):
    def make_inputs(self, row, assistant_completion=None):
        images = [{"type":"image","image":self.images.get(k)} for k in row["images"]]
        prompt = row["question"]
        if row["format"] == "option":
            prompt += "\n\nAnswer with only the letter of the correct option."
        if row.get("inline_images",False):
            content = []
            for i, chunk in enumerate(IMAGE_SLOT.split(prompt)):
                if i % 2:
                    content.append(images[int(chunk)-1])
                elif chunk.strip():
                    content.append({"type":"text","text":chunk})
        else:
            content = [*images, {"type":"text","text":prompt}]
        inputs = self.processor.apply_chat_template(
            [{"role":"user","content":content}], tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors="pt")
        inputs.pop("token_type_ids",None)
        return {k:v.to(self.device) if isinstance(v,torch.Tensor) else v for k,v in inputs.items()}


if __name__ == "__main__":
    index = sys.argv.index("--dataset") if "--dataset" in sys.argv else None
    ssi = index is not None and sys.argv[index+1:index+2] == ["ssi"]
    limit = 24 if ssi else 4
    main(datasets=tuple(TASKS),dataset_loader=load_dataset,runner_factory=Runner,
         score_pairs=score_pairs,is_correct=correct,generation_limit=limit,
         task_protocol={"choices_shown":not ssi,"metric":"exact permutation" if ssi else "option accuracy",
                        "max_image_edge":MAX_EDGE,"max_new_tokens":limit,
                        "grouping":"source item or MMVP pair, merged on exact shared image bytes",
                        "ssi_templates":str(SSI_TEMPLATES) if ssi else None})
