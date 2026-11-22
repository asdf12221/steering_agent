"""Task-scoped persistent steering memory."""
import json
import os


class ExperimentMemory:
    def __init__(self, path, context):
        self.path, self.context = path, context
        self.turns = []

    def load(self):
        if not self.path.exists():
            return self.turns
        with self.path.open("r+b") as stream:
            valid_end = 0
            for line in stream:
                if not line.endswith(b"\n"):
                    stream.truncate(valid_end)
                    break
                event = json.loads(line)
                if event["context"] != self.context:
                    raise RuntimeError(f"Memory fingerprint mismatch: {self.path}")
                self.turns.append(event["trace"])
                valid_end += len(line)
        return self.turns

    def remember(self, trace):
        with self.path.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps({"context":self.context,"trace":trace},ensure_ascii=False)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.turns.append(trace)

