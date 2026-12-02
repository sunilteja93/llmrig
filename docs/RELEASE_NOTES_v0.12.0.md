# LLMRig v0.12.0: Frontier Model Preflight

New read-only command: `llmrig preflight OWNER/REPOSITORY [--json]`. It reports the serialized footprint of one complete listed Safetensors set, the repository revision, declared precision, and the ratio and shortfall relative to total system RAM. Ambiguous or missing size evidence remains unknown. No weights are downloaded and no inference runs.

## Day-zero field validation

On December 1, 2026 (Pacific time), the author ran the development CLI on an Apple M4 Max with 48 GiB RAM. These locally reported results matched a separate Hugging Face metadata audit:

| Repository | Revision | Files | Serialized GB | GiB | RAM ratio | Shortfall GiB |
|---|---|---:|---:|---:|---:|---:|
| Amazon-FMR/Ergo | 5700ec7df58ec686f71aff5705e640c03aa530f9 | 65 | 626.06 | 583.07 | 12.15x | 535.07 |
| Amazon-FMR/Ergo-mxfp8 | badd2eca7a6b08fac13d11766c3b207084f7737c | 65 | 1167.23 | 1087.07 | 22.65x | 1039.07 |
| Amazon-FMR/Ergo-bf16 | f47e685ec4b5095a0880e05cc514a4026859f9ed | 65 | 2215.74 | 2063.57 | 42.99x | 2015.57 |

Reproduce with `llmrig preflight Amazon-FMR/Ergo --json` and the other two exact identifiers. Remote revisions may change. These are serialized file sizes, not measured peak inference memory, runtime compatibility, independent attestation, or proof about offloading or conversion. BF16 is declared configuration dtype, not a tensor-by-tensor inspection. Existing execution planning is unchanged.

PR #85 passed the cross-platform matrix, package checks and CodeQL before merge. Five offline preflight regression tests also passed locally.
