"""Run N OOLONG trec_coarse rows through RLM(gpt-5-mini), accumulate.

Each seed produces a different generated context window. Per-run results
stream to <out-dir>/summary.jsonl. Per-seed full prompts, responses, and
RLM trajectory logs land under <out-dir>/seed_<N>/ for later inspection.

Defaults match paper settings: context_len=131072, gpt-5-mini root + sub,
max_depth=1, counting task offset 0.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from rlm import RLM
from rlm.logger import RLMLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_oolong_trec_coarse import TASK_GROUPS, generate_row, synth_score

_GPT5_MINI_INPUT_PER_TOKEN = 0.25 / 1_000_000
_GPT5_MINI_OUTPUT_PER_TOKEN = 2.00 / 1_000_000


def estimate_cost(usage_summary) -> float:
    """Try usage_summary.total_cost; fall back to token-based gpt-5-mini est."""
    if getattr(usage_summary, "total_cost", None) is not None:
        return usage_summary.total_cost
    return (
        usage_summary.total_input_tokens * _GPT5_MINI_INPUT_PER_TOKEN
        + usage_summary.total_output_tokens * _GPT5_MINI_OUTPUT_PER_TOKEN
    )


def run_one(seed: int, out_dir: Path, args) -> dict:
    row = generate_row(args.context_len, seed, args.temperature,
                       args.task_group, args.task_offset)
    prompt = f"{row['context_window_text']}\n\n{row['question']}"

    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    (seed_dir / "prompt.txt").write_text(prompt)
    (seed_dir / "gold.txt").write_text(row["answer"])
    (seed_dir / "question.txt").write_text(row["question"])

    root_model = args.root_model or args.model
    sub_model = args.sub_model

    rlm_kwargs = dict(
        backend="openai",
        backend_kwargs={"model_name": root_model},
        max_depth=args.max_depth,
        max_iterations=args.max_iterations,
        max_budget=args.max_budget,
        logger=RLMLogger(log_dir=str(seed_dir)),
        verbose=args.verbose,
    )
    if sub_model and sub_model != root_model:
        rlm_kwargs["other_backends"] = ["openai"]
        rlm_kwargs["other_backend_kwargs"] = [{"model_name": sub_model}]

    rlm = RLM(**rlm_kwargs)

    t0 = time.perf_counter()
    result = rlm.completion(prompt)
    wall = time.perf_counter() - t0

    (seed_dir / "response.txt").write_text(result.response)

    scored = synth_score(row, result.response)
    cost = estimate_cost(result.usage_summary)
    return {
        "seed": seed,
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
        "wall_sec": round(wall, 2),
        "input_tokens": result.usage_summary.total_input_tokens,
        "output_tokens": result.usage_summary.total_output_tokens,
        "cost_usd": round(cost, 4),
        "response": result.response,
    }


def default_out_dir(args) -> Path:
    """./runs/rlm_<root>[_sub_<sub>]_<group><offset>_<ctxk>k/

    Includes both root and sub model so RLM(gpt-5-mini) and
    RLM(gpt-5,sub=gpt-5-mini) write to different directories.
    """
    ctx_k = args.context_len // 1024
    root = args.root_model or args.model
    sub = args.sub_model
    config = root if (not sub or sub == root) else f"{root}_sub_{sub}"
    return Path(f"./runs/rlm_{config}_{args.task_group}{args.task_offset:+d}_{ctx_k}k")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=list(range(1, 26)),
                        help="Seeds to run (default: 1..25).")
    parser.add_argument("--context-len", type=int, default=131072,
                        help="Paper default: 131072.")
    parser.add_argument("--temperature", type=int, default=4)
    parser.add_argument("--task-group", default="counting", choices=TASK_GROUPS)
    parser.add_argument("--task-offset", type=int, default=0)
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--root-model", default=None)
    parser.add_argument("--sub-model", default=None)
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--max-budget", type=float, default=5.0,
                        help="Per-run USD cap. Default 5.0.")
    parser.add_argument("--out-dir", default=None,
                        help="Output root for this experiment "
                             "(default: ./runs/rlm_<group><offset>_<ctxk>k).")
    parser.add_argument("--verbose", action="store_true",
                        help="Pipe full RLM rich output to stdout (default: quiet).")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set.")

    out_dir = Path(args.out_dir) if args.out_dir else default_out_dir(args)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.jsonl"
    config_path = out_dir / "config.json"
    config_path.write_text(json.dumps({
        k: v for k, v in vars(args).items()
    }, indent=2, default=str))
    print(f"out_dir: {out_dir}")

    results = []
    t_total = time.perf_counter()
    for i, seed in enumerate(args.seeds, 1):
        print(f"\n[{i}/{len(args.seeds)}] seed={seed} starting at "
              f"{time.strftime('%H:%M:%S')}", flush=True)
        try:
            r = run_one(seed, out_dir, args)
        except Exception as e:
            r = {"seed": seed, "error": str(e), "score": 0.0,
                 "cost_usd": 0.0, "wall_sec": 0.0,
                 "input_tokens": 0, "output_tokens": 0}
            print(f"  ERROR: {e}", flush=True)
        results.append(r)
        with summary_path.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"  score={r['score']} cost=${r['cost_usd']:.3f} "
              f"wall={r['wall_sec']:.1f}s "
              f"tokens(in/out)={r.get('input_tokens', 0)}/{r.get('output_tokens', 0)}",
              flush=True)

    total_wall = time.perf_counter() - t_total

    print("\n========== Batch summary ==========")
    scored = [r for r in results if "error" not in r]
    print(f"runs: {len(results)} ({len(scored)} successful)")
    if scored:
        print(f"mean score: {sum(r['score'] for r in scored) / len(scored):.3f}")
        print(f"total cost: ${sum(r['cost_usd'] for r in scored):.3f}")
        print(f"mean cost:  ${sum(r['cost_usd'] for r in scored) / len(scored):.3f}")
        print(f"total wall: {total_wall:.0f}s ({total_wall/60:.1f}m)")
        print(f"mean wall:  {sum(r['wall_sec'] for r in scored) / len(scored):.1f}s")
    print(f"out_dir: {out_dir}")


if __name__ == "__main__":
    main()
