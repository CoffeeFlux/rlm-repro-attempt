"""Run one OOLONG trec_coarse row through RLM(gpt-5-mini).

Generates one trec_coarse context+question in-process using OOLONG's own
generator code (vendored under user-docs/oolong_gen/), then hands the blob
to the RLM and scores via OOLONG's synth answer parser.

trec_coarse is not published on HF (TREC license, presumably), so we run
the OOLONG generator the same way the RLM paper authors would have. The
exact (context, question, gold) triple is determined by `--seed` and
`--temperature`; paper rows are not reproducible because OOLONG's
generate_dataset.py randomizes both per window without pinning.

See user-docs/REPRODUCE_OOLONG_TREC_COARSE.md for setup.
"""

import argparse
import ast
import os
import random
import sys
from contextlib import contextmanager
from datetime import datetime

from rlm import RLM
from rlm.logger import RLMLogger


# ---- Vendored OOLONG generator import shim ----
# OOLONG's modules use bare relative imports and a relative validated_data
# path, so we add oolong_gen/ to sys.path and chdir to it for the duration
# of dataset construction.
OG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oolong_gen")
if OG_DIR not in sys.path:
    sys.path.insert(0, OG_DIR)


@contextmanager
def _in_oolong_dir():
    old = os.getcwd()
    os.chdir(OG_DIR)
    try:
        yield
    finally:
        os.chdir(old)


TASK_GROUPS = ("counting", "user", "temporal")


def generate_row(
    context_len: int,
    seed: int,
    temperature: int,
    task_group: str = "counting",
    task_offset: int = 0,
) -> dict:
    """Build one trec_coarse (context, question, gold) triple via OOLONG.

    Args:
        context_len: target chars for the constructed context window.
        seed: passed to OOLONG construct_context (pins torch/np/random).
        temperature: softmax temperature for the label distribution
            (OOLONG's generator picks this randomly from 2..6; we pin it).
        task_group: one of "counting", "user", "temporal".
        task_offset: index within that group's tasks list. Negatives allowed
            (e.g. -1 = last task in the group). For temporal, -1 is reliably
            a "for how many months is label X the single most freq" question.

    Returns a dict shaped like an OOLONG HF row (the fields synth_score
    needs): `context_window_text`, `question`, `answer`, `answer_type`,
    `task`, `context_len`, `id`.
    """
    if task_group not in TASK_GROUPS:
        sys.exit(f"task_group must be one of {TASK_GROUPS}, got {task_group!r}")
    # Pin the top-level random seed so OOLONG's later random.randint/choice
    # calls (in task_constructors / generate_dataset) are also deterministic.
    random.seed(seed)
    with _in_oolong_dir():
        from datasets_loader import TREC_Coarse
        from EvalContextWindow import EvalContextWindow

        trec = TREC_Coarse()
        window = EvalContextWindow(
            trec,
            num_label_classes=len(trec.label_list),
            context_len=context_len,
            temperature=temperature,
            seed=seed,
        )
        # OOLONG's get_prompt shuffles with a hard-coded seed=42, so the
        # rendered text is deterministic given window contents.
        context_window_text, _with_labels = window.get_prompt(seed=seed)

    tasks = {
        "counting": window.counting_tasks.tasks,
        "user":     window.user_tasks.tasks,
        "temporal": window.temporal_tasks.tasks,
    }[task_group]
    if not tasks:
        sys.exit(f"No {task_group} tasks generated for seed={seed} context_len={context_len}.")
    if not -len(tasks) <= task_offset < len(tasks):
        sys.exit(
            f"task_offset {task_offset} out of range for {task_group} "
            f"(generated {len(tasks)} tasks)."
        )
    task = tasks[task_offset]

    return {
        "id": f"local-seed{seed}-len{context_len}-{task_group}{task_offset}",
        "context_len": context_len,
        "task_group": task_group,
        "task_offset": task_offset,
        "context_window_text": context_window_text,
        "question": task.question,
        # Match the HF-row encoding: str(list) so synth_score's
        # ast.literal_eval round-trips.
        "answer": str(list(task.answer)),
        "answer_type": str(task.answer_type),
        "task": str(task.task_type),
    }


# ---- OOLONG scorer (vendored from abertsch72/oolong src/eval/eval_helpers.py) ----

def synth_attempt_answer_parse(answer: str):
    parse_confidence = "low"
    if ":" not in answer:
        if len(answer) < 20:
            return answer, parse_confidence
        return answer.split()[-1], parse_confidence
    candidate_answer = answer.split(":")[-1].strip()
    candidate_answer = candidate_answer.replace("*", "")
    candidate_answer = candidate_answer.replace("[", "").replace("]", "")
    parse_confidence = "med"
    if "User:" in answer or "Answer:" in answer or "Date:" in answer or "Label" in answer:
        parse_confidence = "high"
    if len(candidate_answer) < 20:
        parse_confidence = "vhigh"
    elif "more common" in candidate_answer:
        candidate_answer = "more common"
    elif "less common" in candidate_answer:
        candidate_answer = "less common"
    elif "same frequency" in candidate_answer:
        candidate_answer = "same frequency"
    return candidate_answer, parse_confidence


def synth_score(datapoint: dict, output: str) -> dict:
    score = 0.0
    raw_answer = datapoint["answer"]
    if "datetime" in raw_answer:
        gold = datetime.strptime(raw_answer, "[datetime.date(%Y, %m, %d)]")
    else:
        gold = ast.literal_eval(raw_answer)[0]
    trimmed, parse_confidence = synth_attempt_answer_parse(output)
    if str(trimmed) == str(gold):
        score = 1.0
    elif str(trimmed) in ("more common", "less common", "same frequency"):
        if str(trimmed) in str(gold):
            score = 1.0
    elif datapoint["answer_type"] == "ANSWER_TYPE.NUMERIC":
        try:
            score = 0.75 ** abs(int(gold) - int(trimmed))
        except Exception:
            parse_confidence = "low"
    elif datapoint["answer_type"] == "ANSWER_TYPE.DATE":
        try:
            import dateutil.parser
            score = float(dateutil.parser.parse(trimmed) == gold)
        except Exception:
            parse_confidence = "low"
    return {
        "attempted_parse": str(trimmed),
        "parse_confidence": parse_confidence,
        "score": score,
        "gold": str(gold),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-len", type=int, default=8192,
                        help="Target context length in chars (default: 8192).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for OOLONG construct_context (default 42).")
    parser.add_argument("--temperature", type=int, default=4,
                        help="Label-distribution softmax temperature, 2..6 (default 4).")
    parser.add_argument("--task-group", default="counting", choices=TASK_GROUPS,
                        help="Which task family to pick from (default: counting).")
    parser.add_argument("--task-offset", type=int, default=0,
                        help="Index within the task group; negatives allowed "
                             "(default 0). For temporal, -1 reliably picks a "
                             "'months X is single most freq' question.")
    parser.add_argument("--model", default="gpt-5-mini",
                        help="Default for both root and sub LM (default: gpt-5-mini).")
    parser.add_argument("--root-model", default=None)
    parser.add_argument("--sub-model", default=None)
    parser.add_argument("--max-depth", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=30)
    parser.add_argument("--max-budget", type=float, default=None,
                        help="Hard USD cap; RLM stops if exceeded. Default: no cap.")
    parser.add_argument("--log-dir", default="./logs")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set in the environment.")

    row = generate_row(args.context_len, args.seed, args.temperature,
                       args.task_group, args.task_offset)
    print(f"Generated trec_coarse row id={row['id']} context_len={row['context_len']} "
          f"task={row['task']} answer_type={row['answer_type']}")
    print(f"Question:\n  {row['question']}")
    print(f"Gold answer: {row['answer']}")
    print(f"Context length (chars): {len(row['context_window_text'])}")

    prompt = f"{row['context_window_text']}\n\n{row['question']}"

    root_model = args.root_model or args.model
    sub_model = args.sub_model

    rlm_kwargs = dict(
        backend="openai",
        backend_kwargs={"model_name": root_model},
        max_depth=args.max_depth,
        max_iterations=args.max_iterations,
        max_budget=args.max_budget,
        logger=RLMLogger(log_dir=args.log_dir),
        verbose=True,
    )
    if sub_model and sub_model != root_model:
        rlm_kwargs["other_backends"] = ["openai"]
        rlm_kwargs["other_backend_kwargs"] = [{"model_name": sub_model}]

    rlm = RLM(**rlm_kwargs)
    result = rlm.completion(prompt)

    print("\n========== Model response ==========")
    print(result.response)

    scored = synth_score(row, result.response)
    print("\n========== OOLONG score ==========")
    print(scored)


if __name__ == "__main__":
    main()
