"""Stream Qwen's generated thinking text into the task workflow log."""
from datetime import datetime
import json
import re
from uuid import uuid4


class ThinkingTrace:
    def __init__(self, root, context, tokenizer, close_id, eos_ids, budget=256):
        self.tokenizer = tokenizer
        self.close_id = close_id
        self.eos_ids = set(eos_ids)
        self.ids = []
        self.first = True  # generate() first sends the input prompt to the streamer.
        self.emitted = 0
        self.budget = budget
        self.update_every = 64 if budget > 512 else 16
        self.path = None
        if root is not None and isinstance(context, dict):
            task, trial, fold = (context.get(key) for key in ("task", "trial", "fold"))
            if (task in {"cv", "perception", "spacecast"} and isinstance(trial, str)
                    and re.fullmatch(r"trial-\d{4}", trial) and fold in {None, "fold-0", "fold-1", "fold-2"}):
                self.path = root / task / "activity.jsonl"
                self.fields = dict(task=task, trial=trial, fold=fold, trace_id=uuid4().hex)

    def write(self, state, *, close=None, action=None):
        if self.path is None:
            return
        row = dict(**self.fields, kind="planner_thinking", state=state,
                   time=datetime.now().astimezone().isoformat(timespec="microseconds"),
                   tokens=len(self.ids), text=self.tokenizer.decode(self.ids, skip_special_tokens=True).strip(),
                   closed=close, action=action, budget=self.budget)
        with self.path.open("ab", buffering=0) as log:
            log.write((json.dumps(row, ensure_ascii=False) + "\n").encode())

    def put(self, value):
        if self.first:
            self.first = False
            return
        for token in value.reshape(-1).tolist():
            if token not in self.eos_ids:
                self.ids.append(token)
        if self.ids and (self.emitted == 0 or len(self.ids) - self.emitted >= self.update_every):
            self.emitted = len(self.ids)
            self.write("generating")

    def end(self):
        pass  # The caller records whether the model closed the block and which action won.
