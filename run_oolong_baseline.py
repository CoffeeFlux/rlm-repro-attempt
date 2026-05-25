"""Base-LLM baseline for OOLONG trec_coarse — no RLM scaffold.

Generates the same trec_coarse rows as run_oolong_batch.py (matched by
seed → identical context + gold answer), then sends each to a base OpenAI
model via Chat Completions, then scores with OOLONG's synth scorer.

Matches OOLONG's eval_script_batched.py baseline shape:
  system = "You are a helpful assistant." + context_window_text
          (two text parts in one system message)
  user   = question
  reasoning_effort = "medium"  (paper setting for GPT-5)

Per-seed prompts, responses, and per-call usage details (incl. reasoning_tokens)
are saved under <out-dir>/seed_<N>/. Summary jsonl at <out-dir>/summary.jsonl.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import openai

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_oolong_trec_coarse import TASK_GROUPS, generate_row, synth_score


_PRICING = {
    "gpt-5":        {"in": 1.25, "out": 10.00},
    "gpt-5-mini":   {"in": 0.25, "out":  2.00},
    "gpt-5-nano":   {"in": 0.05, "out":  0.40},
}


def estimate_cost(model: str, in_tok: int, out_tok: int) -> float:
    p = _PRICING.get(model)
    if not p:
        return 0.0
    return (in_tok * p["in"] + out_tok * p["out"]) / 1_000_000


def call_base(client: openai.OpenAI, model: str, row: dict,
              reasoning_effort: str) -> dict:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": [
                {"type": "text", "text": "You are a helpful assistant."},
                {"type": "text", "text": row["context_window_text"]},
            ]},
            {"role": "user", "content": row["question"]},
        ],
        reasoning_effort=reasoning_effort,
    )
    wall = time.perf_counter() - t0
    out = resp.choices[0].message.content or ""
    u = resp.usage
    cdet = getattr(u, "completion_tokens_details", None)
    pdet = getattr(u, "prompt_tokens_details", None)
    return {
        "response": out,
        "wall_sec": round(wall, 2),
        "input_tokens": u.prompt_tokens,
        "output_tokens": u.completion_tokens,
        "reasoning_tokens": getattr(cdet, "reasoning_tokens", None) if cdet else None,
        "cached_tokens": getattr(pdet, "cached_tokens", None) if pdet else None,
        "finish_reason": resp.choices[0].finish_reason,
    }


def run_one(client, model, seed, out_dir: Path, args) -> dict:
    row = generate_row(args.context_len, seed, args.temperature,
                       args.task_group, args.task_offset)

    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    prompt_repr = (
        "[system: 'You are a helpful assistant.']\n"
        "[system: <context_window_text below>]\n\n"
        f"{row['context_window_text']}\n\n"
        f"[user]\n{row['question']}\n"
    )
    (seed_dir / "prompt.txt").write_text(prompt_repr)
    (seed_dir / "question.txt").write_text(row["question"])
    (seed_dir / "gold.txt").write_text(row["answer"])

    try:
        out = call_base(client, model, row, args.reasoning_effort)
    except Exception as e:
        return {"seed": seed, "model": model, "error": str(e), "score": 0.0,
                "cost_usd": 0.0, "wall_sec": 0.0,
                "input_tokens": 0, "output_tokens": 0,
                "reasoning_tokens": None, "cached_tokens": None}

    (seed_dir / "response.txt").write_text(out["response"])
    scored = synth_score(row, out["response"])
    cost = estimate_cost(model, out["input_tokens"], out["output_tokens"])
    return {
        "seed": seed,
        "model": model,
        "id": row["id"],
        "context_len": row["context_len"],
        "task_group": row["task_group"],
        "task_offset": row["task_offset"],
        "task": row["task"],
        "answer_type": row["answer_type"],
        "gold": scored["gold"],
        "attempted_parse": scored["attempted_parse"],
        "parse_confidence": scored["parse_confidence"],
        "score": scored["score"],
        "wall_sec": out["wall_sec"],
        "input_tokens": out["input_tokens"],
        "output_tokens": out["output_tokens"],
        "reasoning_tokens": out["reasoning_tokens"],
        "cached_tokens": out["cached_tokens"],
        "finish_reason": out["finish_reason"],
        "cost_usd": round(cost, 4),
        "response": out["response"],
    }


def default_out_dir(args) -> Path:
    ctx_k = args.context_len // 1024
    suffix = f"{args.task_group}{args.task_offset:+d}"
    return Path(f"./runs/base_{args.model}_{suffix}_{ctx_k}k")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt-5-mini",
                   choices=sorted(_PRICING.keys()))
    p.add_argument("--seeds", type=int, nargs="+",
                   default=list(range(1, 26)),
                   help="Seeds to run (default: 1..25).")
    p.add_argument("--context-len", type=int, default=131072)
    p.add_argument("--temperature", type=int, default=4)
    p.add_argument("--task-group", default="counting", choices=TASK_GROUPS)
    p.add_argument("--task-offset", type=int, default=0)
    p.add_argument("--reasoning-effort", default="medium",
                   choices=["low", "medium", "high", "minimal"])
    p.add_argument("--out-dir", default=None,
                   help="Output root (default: ./runs/base_<model>_<group><offset>_<ctxk>k).")
    args = p.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.")

    out_dir = Path(args.out_dir) if args.out_dir else default_out_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.jsonl"
    (out_dir / "config.json").write_text(
        json.dumps({k: v for k, v in vars(args).items()}, indent=2, default=str))
    print(f"out_dir: {out_dir}")

    client = openai.OpenAI()
    results = []
    t_total = time.perf_counter()
    for i, seed in enumerate(args.seeds, 1):
        print(f"[{i}/{len(args.seeds)}] {args.model} seed={seed} ...",
              end="", flush=True)
        r = run_one(client, args.model, seed, out_dir, args)
        results.append(r)
        with summary_path.open("a") as f:
            f.write(json.dumps(r) + "\n")
        if "error" in r:
            print(f" ERROR: {r['error']}", flush=True)
        else:
            print(f" score={r['score']} cost=${r['cost_usd']:.3f} "
                  f"wall={r['wall_sec']:.1f}s "
                  f"in/out/reason={r['input_tokens']}/{r['output_tokens']}/"
                  f"{r['reasoning_tokens']}",
                  flush=True)

    total_wall = time.perf_counter() - t_total
    scored = [r for r in results if "error" not in r]
    print(f"\n========== Baseline summary ({args.model}) ==========")
    print(f"runs: {len(results)} ({len(scored)} successful)")
    if scored:
        print(f"mean score:      {sum(r['score'] for r in scored) / len(scored):.3f}")
        rsoning = [r['reasoning_tokens'] for r in scored if r['reasoning_tokens'] is not None]
        if rsoning:
            print(f"mean reasoning:  {sum(rsoning)/len(rsoning):.0f} tokens "
                  f"(min={min(rsoning)}, max={max(rsoning)})")
        print(f"total cost:      ${sum(r['cost_usd'] for r in scored):.3f}")
        print(f"mean cost:       ${sum(r['cost_usd'] for r in scored) / len(scored):.4f}")
        print(f"total wall:      {total_wall:.0f}s ({total_wall/60:.1f}m)")
        print(f"mean wall:       {sum(r['wall_sec'] for r in scored) / len(scored):.1f}s")
    print(f"out_dir: {out_dir}")


if __name__ == "__main__":
    main()
