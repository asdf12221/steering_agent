"""Serve local Qwen3.5 planning requests on one GPU or a dedicated pair."""
import argparse
import json
import os
import socket
from pathlib import Path
from steering_planner_thinking import ThinkingTrace


def request(endpoint, payload):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(600 if payload.get("trace") else 180)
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
    ap.add_argument("--thinking-tokens", type=int, default=0, help="Enable Qwen thinking before each ballot, with this token cap.")
    ap.add_argument("--activity-root", type=Path, help="Campaign directory for streaming ballot traces.")
    ap.add_argument("--shard", action="store_true", help="Split weights across exactly two CUDA devices without CPU offload.")
    ap.add_argument("--placement", type=Path, help="Write verified model placement to this JSON file.")
    args = ap.parse_args()
    if args.thinking_tokens < 0:
        ap.error("--thinking-tokens must be nonnegative")
    count = 2 if args.shard else 1
    if torch.cuda.device_count() != count:
        raise RuntimeError(f"Expose exactly {count} dedicated planner CUDA devices")
    torch.set_num_threads(3)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    mapping = dict(device_map="balanced", max_memory={i: "12GiB" for i in range(count)}) if args.shard else dict(device_map={"": "cuda:0"})
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa", **mapping).eval()
    device = model.get_input_embeddings().weight.device
    weight_bytes = {}
    for param in model.parameters():
        key = str(param.device)
        weight_bytes[key] = weight_bytes.get(key, 0) + param.numel() * param.element_size()
    if set(weight_bytes) != {f"cuda:{i}" for i in range(count)}:
        raise RuntimeError(f"Model must use all selected CUDA devices and no CPU offload: {weight_bytes}")
    placement = dict(gpus=os.environ.get("CUDA_VISIBLE_DEVICES"), weight_bytes=weight_bytes,
                     model=str(args.model.resolve()), input_device=str(device), thinking_tokens=args.thinking_tokens,
                     device_map={name: str(d) for name, d in model.hf_device_map.items()})
    tok = processor.tokenizer
    if args.thinking_tokens:
        closing = tok.encode("</think>", add_special_tokens=False)
        if len(closing) != 1:
            raise RuntimeError("Expected a single Qwen </think> token")
        close_id = closing[0]
        eos = model.generation_config.eos_token_id or tok.eos_token_id
        eos_ids = list(dict.fromkeys([close_id, *(eos if isinstance(eos, list) else [eos])]))
        suffix = tok.encode("</think>\n\n", add_special_tokens=False)

    def ballot(prompt, context, label_ids):
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        trace = None
        closed = None
        if args.thinking_tokens:
            trace = ThinkingTrace(args.activity_root, context, tok, close_id, eos_ids, args.thinking_tokens)
            trace.write("generating")
        try:
            with torch.inference_mode():
                if trace is not None:
                    generated = model.generate(**inputs, max_new_tokens=args.thinking_tokens,
                        do_sample=False, eos_token_id=eos_ids, pad_token_id=tok.eos_token_id, streamer=trace)
                    closed = generated[0, -1].item() == close_id
                    # Condition the same constrained vote on the thinking tokens, closing a truncated block explicitly.
                    ids = torch.cat((inputs.input_ids, inputs.input_ids.new_tensor([trace.ids + suffix])), dim=1)
                    logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
                else:
                    logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1]
                probs = logits[label_ids].float().softmax(0).cpu()
            if not torch.isfinite(probs).all():
                raise RuntimeError("Nonfinite ballot scores")
            return probs, trace, closed
        except Exception:
            if trace is not None:
                trace.write("failed", close=closed)
            raise

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        if args.placement:
            temporary = args.placement.with_suffix(".tmp")
            temporary.write_text(json.dumps(placement, indent=2) + "\n")
            temporary.replace(args.placement)
        listener.bind(str(args.socket))
        listener.listen()
        print(f"Planner ready on GPUs {placement['gpus']}; weights {weight_bytes}; thinking cap {args.thinking_tokens}", flush=True)
        try:
            while True:
                conn, _ = listener.accept()
                with conn, conn.makefile("rwb") as stream:
                    try:
                        payload = json.loads(stream.readline(262144))
                        if payload.get("health"):
                            result = {**placement, "memory_bytes":sum(torch.cuda.memory_allocated(i) for i in range(count)),
                                      "peak_reserved_bytes":sum(torch.cuda.max_memory_reserved(i) for i in range(count))}
                        elif payload.get("explain"):
                            prompt = processor.apply_chat_template(
                                payload["chat"], tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
                            inputs = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
                            with torch.inference_mode():
                                result_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False,
                                                            pad_token_id=tok.eos_token_id)
                            result = {"explanation": tok.decode(
                                result_ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()}
                        else:
                            labels = payload["labels"]
                            assert 1 <= len(labels) <= 5 and len(set(labels)) == len(labels)
                            assert all(label in "ABCDS" and len(label) == 1 for label in labels)
                            tokens = [tok.encode(label, add_special_tokens=False) for label in labels]
                            assert all(len(t) == 1 for t in tokens)
                            prompt = processor.apply_chat_template(
                                payload["chat"],tokenize=False,add_generation_prompt=True,
                                enable_thinking=bool(args.thinking_tokens))
                            probs, trace, closed = ballot(prompt, payload.get("trace"), [t[0] for t in tokens])
                            result = {"action":labels[int(probs.argmax())],
                                      "probabilities":dict(zip(labels,probs.tolist(),strict=True))}
                            if trace is not None:
                                trace.write("done", close=closed, action=result["action"])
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
