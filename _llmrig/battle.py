"""Blind, interactive comparisons of two installed Ollama models."""
import argparse
import random
import shutil
import sys
import textwrap
from itertools import zip_longest
from collections import Counter
from pathlib import Path

HOST = "http://127.0.0.1:11434"


def _tag(name):
    return name if ":" in name.split("/")[-1] else name + ":latest"


def _installed(legacy, names):
    data, _ = legacy.http_json(HOST + "/api/tags", timeout=5)
    models = {_tag(m["name"]): m for m in data["models"]}
    pair = []
    for name in names:
        model = models.get(_tag(name))
        if not model:
            raise ValueError(f"Model {name} is missing. Check ollama list.")
        if model.get("remote_model") or model.get("remote_host") or name.endswith((":cloud", "-cloud")):
            raise ValueError("Use two local models without cloud routing.")
        pair.append(model)
    if pair[0].get("digest") and pair[0]["digest"] == pair[1].get("digest"):
        raise ValueError("Both tags point to the same model.")
    return pair


def _sample(legacy, model, prompt, args):
    result = legacy.ollama_generate(HOST, model, prompt, args.context, args.tokens)
    answer = result.get("response")
    if result.get("error") or result.get("done") is not True or not isinstance(answer, str) or not answer.strip():
        raise ValueError("Incomplete or empty response. Try a larger --tokens limit.")
    # Keep generated terminal controls out of the voting interface.
    answer = "".join(c for c in answer if c.isprintable() or c in "\n\t")
    if result.get("done_reason") == "length":
        answer += "\n[output limit reached]"
    speed = legacy.speed_metrics(result)["generation_tps"]
    size = legacy.running_model_details(HOST, model).get("size_bytes")
    rate = f"{speed:.1f} tok/s" if speed is not None else "speed unavailable"
    memory = f"{size / 2**30:.2f} GiB resident" if size else "memory unavailable"
    return answer, f"{model} | {rate} | {memory}"


def _display(left, right):
    width = min(100, (shutil.get_terminal_size().columns - 5) // 2)
    # Preserve indentation and wide Unicode on narrow or non-interactive consoles.
    if width < 48 or not sys.stdout.isatty() or not (left + right).isascii():
        print(f"\n--- Answer A ---\n{left}\n\n--- Answer B ---\n{right}")
        return

    def lines(answer):
        for line in answer.expandtabs(4).splitlines():
            yield from textwrap.wrap(line, width, replace_whitespace=False) or [""]

    print(f"\n{'Answer A':<{width}} | Answer B")
    for a, b in zip_longest(lines(left), lines(right), fillvalue=""):
        print(f"{a:<{width}} | {b}")


def _prompts(args):
    if args.prompts:
        with args.prompts.open(encoding="utf-8-sig") as source:
            for line in source:
                if line.strip():
                    yield line.rstrip("\r\n")
    elif args.prompt:
        yield args.prompt
    else:
        while True:
            prompt = input("Prompt (blank to finish): ")
            if not prompt.strip():
                return
            yield prompt


def command(argv, legacy):
    parser = argparse.ArgumentParser(prog="llmrig battle", description=__doc__)
    parser.add_argument("models", nargs=2, metavar="MODEL")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prompt", help="One prompt")
    group.add_argument("--prompts", type=Path, help="UTF-8 file, one prompt per line")
    parser.add_argument("--context", type=int, default=4096, help="Requested context (4096)")
    parser.add_argument("--tokens", type=int, default=512, help="Output limit (512)")
    args = parser.parse_args(argv)
    if min(args.context, args.tokens) <= 0 or args.tokens > args.context:
        parser.error("Require 0 < tokens <= context")
    if args.prompt is not None and not args.prompt.strip():
        parser.error("Provide a nonempty prompt")
    if len({_tag(n) for n in args.models}) != 2:
        parser.error("Provide two different models")
    wins = Counter()
    ties = skipped = 0
    status = 0
    try:
        models = _installed(legacy, args.models)
        print(f"Sending prompts to Ollama at {HOST}. Labels shuffle each round.")
        for number, prompt in enumerate(_prompts(args), 1):
            print(f"\nRound {number} | {prompt}")
            order = args.models.copy()
            random.SystemRandom().shuffle(order)
            results = [_sample(legacy, name, prompt, args) for name in order]
            _display(results[0][0], results[1][0])
            while True:
                vote = input("\nVote [A/B/Tie/Skip/Quit]: ").strip().lower()
                if vote in ("a", "b", "t", "tie", "s", "skip", "q", "quit"):
                    break
            if vote.startswith("q"):
                break
            if vote.startswith("s"):
                skipped += 1
                continue
            if vote.startswith("t"):
                ties += 1
            else:
                wins[order["ab".index(vote)]] += 1
            for label, (_, detail) in zip("AB", results):
                print(f"{label}: {detail}")
    except EOFError:
        print("\nInput ended.")
    except KeyboardInterrupt:
        status = 130
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"Battle stopped. Check Ollama and your inputs. {exc}", file=sys.stderr)
        status = 1
    total = sum(wins.values()) + ties
    print(f"\n{total} votes | ties: {ties} | {skipped} skipped")
    if total:
        for name, model in zip(args.models, models):
            params = (model.get("details") or {}).get("parameter_size", "?")
            print(f"{name} ({params}): {wins[name]}/{total} wins ({wins[name] / total:.1%})")
    return status
