"""Keep the Qwen3.5 steering planner on one GPU and serve local action requests."""
import argparse
import json
import socket
from pathlib import Path


def request(endpoint, payload):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(180)
        connection.connect(str(endpoint))
        with connection.makefile("rwb") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False).encode() + b"\n")
            stream.flush()
            result = json.loads(stream.readline())
    if "error" in result:
        raise RuntimeError(result["error"])
    return result


def main():
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--socket", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    args = ap.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose only the dedicated planner GPU")
    torch.set_num_threads(3)
    device = torch.device("cuda:0")
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": str(device)}, attn_implementation="sdpa").eval()
    assert {p.device for p in model.parameters()} == {device}
    tok = processor.tokenizer

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(args.socket))
        listener.listen()
        print(f"Planner ready on CUDA_VISIBLE_DEVICES; "
              f"{torch.cuda.memory_allocated()/2**30:.2f} GiB loaded", flush=True)
        try:
            while True:
                conn, _ = listener.accept()
                with conn, conn.makefile("rwb") as stream:
                    try:
                        payload = json.loads(stream.readline(262144))
                        if payload.get("health"):
                            result = {"model":str(args.model.resolve()),"memory_bytes":torch.cuda.memory_allocated()}
                        else:
                            labels = payload["labels"]
                            assert 1 <= len(labels) <= 5 and len(set(labels)) == len(labels)
                            assert all(label in "ABCDS" and len(label) == 1 for label in labels)
                            tokens = [tok.encode(label, add_special_tokens=False) for label in labels]
                            assert all(len(t) == 1 for t in tokens)
                            prompt = processor.apply_chat_template(
                                payload["chat"],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                            inputs = tok(prompt, add_special_tokens=False, return_tensors="pt").to(device)
                            with torch.inference_mode():
                                logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0,-1]
                                probs = logits[[t[0] for t in tokens]].float().softmax(0).cpu()
                            assert torch.isfinite(probs).all()
                            result = {"action":labels[int(probs.argmax())],
                                      "probabilities":dict(zip(labels,probs.tolist(),strict=True))}
                    except Exception as exc:
                        result = {"error":f"{type(exc).__name__}: {exc}"}
                    try:
                        stream.write(json.dumps(result).encode()+b"\n")
                        stream.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
        finally:
            args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
