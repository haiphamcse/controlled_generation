"""
Evaluate selection strategies on a single MBPP problem.

Generates n samples via Ollama (local), then ranks with:
  1. pass@1 (average pass rate)
  2. Best-of-n (logprob)
  3. MBR (edit similarity)
  4. MBR (exec similarity)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
import datasets

datasets.logging.set_verbosity_error()
import jellyfish
from openai import OpenAI

from utils import (
    execute_tests,
    execute_codes,
    make_prompt,
    extract_code,
    extract_func_calls,
)

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY", "ollama")
DEFAULT_MODEL = "qwen2.5-coder:7b"

client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)

METHODS = ["pass@1", "logprob", "edit", "exec"]


# -- Generation ---------------------------------------------------------------


def _generate_one(prompt, model, **kwargs):
    """Generate a single code sample via Ollama and extract its average log-probability.

    Use ``client.chat.completions.create`` with ``logprobs=True`` and
    ``top_logprobs=1``.  Extract the code from the response with
    ``extract_code``.

    Returns:
        tuple[str, float]: ``(code, avg_logprob)`` where *avg_logprob* is the
        mean of per-token log-probabilities, or ``float("-inf")`` when
        log-probabilities are unavailable.
    """
    # TODO: implement this function

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        logprobs=True,
        top_logprobs=1,
        **kwargs,
    )
    choice = response.choices[0]
    content = choice.message.content
    code = extract_code(content)

    logprobs_obj = choice.logprobs

    if logprobs_obj is None or logprobs_obj.content is None:
        return code, float("-inf")

    tokens = logprobs_obj.content

    logprobs = []
    for tok in tokens:
        lp = tok.logprob
        if lp is not None:
            logprobs.append(lp)

    if not logprobs:
        return code, float("-inf")

    avg_logprob = sum(logprobs) / len(logprobs)
    return code, avg_logprob
    # raise NotImplementedError("_generate_one not implemented")


def generate_samples(prompt, model, n, max_workers=8, **kwargs):
    """Generate n samples in parallel (Ollama does not support n>1 per request)."""
    base_seed = kwargs.pop("seed", None)
    codes = [None] * n
    logprobs_per_sample = [None] * n
    done, failed = 0, 0
    # code, _ = _generate_one(prompt, model)
    # rank_by_edit_sim([code for i in range(5)])
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {}
        for i in range(n):
            kw = {**kwargs}
            if base_seed is not None:
                kw["seed"] = base_seed + i
            futs[pool.submit(_generate_one, prompt, model, **kw)] = i
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                codes[i], logprobs_per_sample[i] = fut.result()
            except Exception as e:
                print(f"  sample {i} failed: {e}")
                codes[i] = ""
                logprobs_per_sample[i] = float("-inf")
                failed += 1
            done += 1
            print(f"  sample {done}/{n}")
    if failed:
        print(f"  WARNING: {failed}/{n} samples failed")
    # filter out failed samples
    valid = [(c, lp) for c, lp in zip(codes, logprobs_per_sample) if c != ""]
    if not valid:
        raise RuntimeError("All samples failed to generate")
    codes, logprobs_per_sample = map(list, zip(*valid))
    return codes, logprobs_per_sample


# -- Ranking ------------------------------------------------------------------


def rank_by_logprob(logprobs):
    """Rank sample indices by average log-probability in descending order.

    Args:
        logprobs: list of floats, one per sample.

    Returns:
        list[int]: sample indices sorted from highest to lowest log-probability.
    """
    # TODO: implement this function
    # indices = np.argsort(np.stack(logprobs))
    sorting_logprobs = [(logprobs[i], i) for i in range(len(logprobs))]
    sorting_logprobs = sorted(sorting_logprobs, reverse=True)
    indx = [sorting_logprobs[i][1] for i in range(len(sorting_logprobs))]
    return indx


def rank_by_edit_sim(codes):
    """Rank samples by MBR with normalized Levenshtein (edit) similarity.

    For each pair ``(i, j)`` compute::

        sim(i, j) = 1 - levenshtein_distance(codes[i], codes[j])
                        / max(len(codes[i]), len(codes[j]))

    When both strings are empty, similarity is 1.0.
    Accumulate a *gain* per sample (sum of similarities to all others)
    and return indices sorted by gain in descending order.

    Args:
        codes: list of code strings.

    Returns:
        list[int]: sample indices sorted from highest to lowest gain.
    """
    # TODO: implement this function
    def _edit_sim(a, b):
        max_len = max(len(a), len(b))
        if max_len == 0:
            return 1.0
        return 1 - jellyfish.levenshtein_distance(a, b) / max_len

    cost_matrix = []
    for code in codes:
        cost = [_edit_sim(code, codes[i]) for i in range(len(codes))]
        cost_matrix.append(cost)
    
    gain = [ (sum(cost_matrix[i]),i) for i in range(len(cost_matrix)) ]
    gain_sorted = sorted(gain, reverse=True)
    return [gain_sorted[i][1] for i in range(len(gain_sorted))]


def rank_by_exec_sim(codes, test_list):
    """Rank samples by MBR with execution similarity.

    1. Extract function calls from ``test_list`` with ``extract_func_calls``.
       If there are none, return ``list(range(len(codes)))``.
    2. Execute every sample with ``execute_codes`` (suppress stdout with
       ``contextlib.redirect_stdout(None)``).
    3. For each pair ``(i, j)``, compute::

           sim(i, j) = (matching outputs) / (total function calls)

       If either result is an ``Exception``, ``sim = 0``.
    4. Accumulate gains and return indices sorted by gain descending.

    Args:
        codes: list of code strings.
        test_list: list of assert statements.

    Returns:
        list[int]: sample indices sorted from highest to lowest gain.
    """
    # TODO: implement this function
    func_calls = extract_func_calls(test_list)
    if not func_calls:
        return list(range(len(codes)))
    with contextlib.redirect_stdout(None):
        results = execute_codes(codes, func_calls)
    # results = execute_codes(codes, func_calls)
    
    cost_matrix = []
    for i in range(len(results)):
        cost = []
        for j in range(len(results)):
            if isinstance(results[i], BaseException) or isinstance(results[j], BaseException):
                cost.append(0)
            else:
                # Assumption here is that results[i] is a list
                # num_calls = results[i] == results[j]
                # num_calls = [1 if num_calls[k] == True else 0 for k in range(len(num_calls))]

                matches = sum(1 for k in range(len(results[i])) if results[i][k] == results[j][k])
                sim = matches / len(results[i])
                cost.append(sim)
                # cost.append( sum(num_calls)/len(num_calls)  )
        
        cost_matrix.append(cost)
    
    gain = [ (sum(cost_matrix[i]),i) for i in range(len(cost_matrix)) ]
    gain_sorted = sorted(gain, reverse=True)
    return [gain_sorted[i][1] for i in range(len(gain_sorted))]


    # cost_matrix = []
    # for i in range(len(codes)):
    #     cost = [ (results[i] == results[j]) for j in range(len(results))]
    #     for j in range(len(cost)):
    #         if isinstance(results[j], Exception):  
    #             cost[j] = False
    #         else:
    #             pass

        
    #     # cost_int = [ (1 if cost[j] == True else 0) for j in range(len(cost)) ]
    #     # cost__ = [ (sum(cost_int[j])/len(cost_int)) for j in range(len(cost))  ]
    #     cost_matrix.append(cost)
    # raise NotImplementedError("rank_by_exec_sim not implemented")


# -- Per-problem evaluation ---------------------------------------------------


def evaluate_problem(codes, logprobs, test_list):
    """Evaluate all four selection strategies on a single problem.

    1. Run every sample against the full ``test_list`` using ``execute_tests``
       to obtain a ``passed`` list of booleans.
    2. Build ``picks``: ``[None, logprob_pick, edit_pick, exec_pick]``.
       For exec similarity, use only ``test_list[:1]``.
    3. Compute ``scores``: ``(pass@1, logprob_score, edit_score, exec_score)``
       where pass@1 is the average pass rate and the others are 0 or 1
       depending on whether the picked sample passes.

    Args:
        codes: list of code strings.
        logprobs: list of floats (one per sample).
        test_list: list of assert statements.

    Returns:
        tuple: ``(scores, picks, passed)`` where *scores* is a tuple of 4
        floats, *picks* is a list of 4 (None or int), and *passed* is a
        list of booleans.
    """
    # TODO: implement this function
    # raise NotImplementedError("evaluate_problem not implemented")
    test_results = execute_tests(codes, test_list)
    passed = [r["passed"] for r in test_results]

    # 2. Build picks: [None, logprob_pick, edit_pick, exec_pick]
    logprob_rank = rank_by_logprob(logprobs)
    edit_rank = rank_by_edit_sim(codes)
    exec_rank = rank_by_exec_sim(codes, test_list[:1])  # exec uses only first test

    logprob_pick = logprob_rank[0] if logprob_rank else None
    edit_pick = edit_rank[0] if edit_rank else None
    exec_pick = exec_rank[0] if exec_rank else None
    picks = [None, logprob_pick, edit_pick, exec_pick]

    # 3. Compute scores
    pass_at_1 = sum(passed) / len(passed) if passed else 0.0
    logprob_score = 1.0 if (logprob_pick is not None and passed[logprob_pick]) else 0.0
    edit_score = 1.0 if (edit_pick is not None and passed[edit_pick]) else 0.0
    exec_score = 1.0 if (exec_pick is not None and passed[exec_pick]) else 0.0
    scores = (pass_at_1, logprob_score, edit_score, exec_score)

    return scores, picks, passed

# -- Main ---------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--n", type=int, default=15)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=1618)
    p.add_argument(
        "--index",
        type=int,
        default=13,
        help="Index of the MBPP test problem to evaluate",
    )
    p.add_argument("--output", default="mbpp_eval_results.json")
    args = p.parse_args()

    mbpp = datasets.load_dataset("mbpp", split="test")
    example = mbpp[args.index]
    prompt = make_prompt(example)
    test_list = example["test_list"]
    text = example["text"]

    print(f"Model: {args.model}  n={args.n}")
    print(f"Problem [{args.index}]: {text}")
    print("-" * 70)

    start = time.time()
    gen_kw = dict(temperature=args.temperature, top_p=args.top_p, seed=args.seed)

    print("Generating samples...")
    codes, logprobs = generate_samples(prompt, args.model, args.n, **gen_kw)

    # rank_by_edit_sim(codes)
    print("Evaluating...")
    scores, picks, passed = evaluate_problem(codes, logprobs, test_list)

    print(f"\n{'Method':<12} Score\n" + "-" * 20)
    for m, s in zip(METHODS, scores):
        print(f"{m:<12} {s:.4f}")
    print(f"Total: {time.time()-start:.1f}s")

    for m, s, pick in zip(METHODS, scores, picks):
        if s == 1 and pick is not None:
            print(f"\n--- {m} selected code (sample {pick}) ---")
            print(codes[pick])

    result = dict(
        model=args.model,
        n=args.n,
        task_id=int(example["task_id"]),
        problem=text,
        **{m: s for m, s in zip(METHODS, scores)},
        codes=codes,
        logprobs=logprobs,
        passed=passed,
    )
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Saved → {args.output}")


if __name__ == "__main__":
    main()
