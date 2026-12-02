"""Read-only serialized weight footprint assessment, independent of runtimes."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from urllib.parse import quote

from .hf_artifacts import safetensors_weight_set, explicit_quantization_metadata


def assess(repository, payload, ram_gib, config=None):
    """Assess one complete listed Safetensors set; never infer executability."""
    revision = payload.get("sha")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        revision = None
    siblings = [x for x in payload.get("siblings", ()) if isinstance(x, dict)]
    paths, total, status = safetensors_weight_set(siblings)
    seen = set()
    for item in siblings:
        path = item.get("rfilename") or item.get("path") or ""
        if not isinstance(path, str) or not path.lower().endswith(".safetensors"):
            continue
        if path in seen:
            total, status = None, "duplicate_paths"
        seen.add(path)
        sizes = [item.get("size"), (item.get("lfs") or {}).get("size")
                 if isinstance(item.get("lfs"), dict) else None]
        observed = [v for v in sizes if v is not None]
        if any(type(v) is not int or v <= 0 for v in observed) or len(set(observed)) > 1:
            total, status = None, "invalid_size"
    if not revision:
        total, status = None, "missing_revision"
    metadata = dict(payload)
    if config is not None:
        metadata["config"] = config
    precision, precision_status, _ = explicit_quantization_metadata(metadata)
    cfg = metadata.get("config")
    if precision_status == "unknown" and isinstance(cfg, dict):
        if not cfg.get("quantization_config") and not cfg.get("quantization"):
            dtypes = {cfg[k] for k in ("dtype", "torch_dtype")
                      if isinstance(cfg.get(k), str)}
            if dtypes and dtypes <= {"bfloat16", "bf16"}:
                precision, precision_status = "BF16", "declared_dtype"
    ram = None
    if type(ram_gib) in (int, float) and math.isfinite(ram_gib) and ram_gib > 0:
        ram = int(ram_gib * 2**30)
    ratio = total / ram if total and ram else None
    return {
        "schema_version": "0.1", "repository": repository, "revision": revision,
        "source": "Hugging Face model API file metadata",
        "format": "Safetensors", "precision": precision,
        "precision_status": precision_status, "file_count": len(paths),
        "artifact_size_bytes": total, "metadata_status": status,
        "ram_bytes": ram, "weight_to_ram_ratio": ratio,
        "serialized_weight_shortfall_bytes": max(0, total - ram) if ratio is not None else None,
        "serialized_weight_fit": ("exceeds_ram" if ratio > 1 else "not_ruled_out")
        if ratio is not None else "unknown",
        "runtime_compatibility": "unknown", "inference": "not_run",
        "weight_downloads": False,
        "limitation": "Serialized file size versus total system RAM only; not peak inference memory or proof about offloading, conversion or executability.",
    }


def command(argv, legacy):
    parser = argparse.ArgumentParser(prog="llmrig preflight")
    parser.add_argument("model", help="Exact Hugging Face owner/repository")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", args.model):
        parser.error("expected an exact Hugging Face owner/repository")
    repo = quote(args.model, safe="/")
    try:
        payload, _ = legacy.http_json(
            f"https://huggingface.co/api/models/{repo}?blobs=true", timeout=20)
        if not isinstance(payload, dict) or (payload.get("id") or payload.get("modelId")) != args.model:
            raise ValueError("repository identity mismatch")
        cfg = None
        revision = payload.get("sha")
        if isinstance(revision, str) and re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            if any(isinstance(x, dict) and x.get("rfilename") == "config.json"
                   for x in payload.get("siblings", ())):
                try:
                    candidate, _ = legacy.http_json(
                        f"https://huggingface.co/{repo}/resolve/{revision}/config.json", timeout=20)
                    if isinstance(candidate, dict):
                        cfg = candidate
                except Exception:
                    pass
        result = assess(args.model, payload, legacy.hardware_profile().get("ram_gib"), cfg)
    except Exception:
        print("llmrig preflight: metadata unavailable or invalid", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print("LLMRig Frontier Model Preflight")
        print(f"Model: {result['repository']}")
        print(f"Revision: {result['revision'] or 'unknown'}")
        print(f"Precision: {result['precision'] or 'unknown'}")
        print(f"Weight files: {result['file_count']}")
        size = result["artifact_size_bytes"]
        if size is not None:
            print(f"Serialized weights: {size / 1e9:.2f} GB | {size / 2**30:.2f} GiB")
        else:
            print(f"Serialized weights: unknown ({result['metadata_status']})")
        if result["weight_to_ram_ratio"] is not None:
            print(f"System RAM: {result['ram_bytes'] / 2**30:.2f} GiB")
            print(f"Weight/RAM ratio: {result['weight_to_ram_ratio']:.2f}x")
            print(f"Weight shortfall: {result['serialized_weight_shortfall_bytes'] / 2**30:.2f} GiB")
        print(f"Serialized weight fit: {result['serialized_weight_fit']}")
        print("Runtime compatibility: unknown | Inference: not run")
        print("No weight downloads. " + result["limitation"])
    return 0
