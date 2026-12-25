# Mistral 5 Hyperloom MI350X recipe

This directory preserves the external AITER BF16 GEMM tuning table used by the
12-hour Hyperloom campaign on four AMD Instinct MI350X GPUs. It contains 13
`gfx950`, 256-CU rows selected for the campaign's decode shapes.

The table is **not loaded automatically by vLLM**. The measured recipe used the
same pinned serving image and an AITER/FlyDSL runtime capable of compiling the
named kernels. To select this table in a compatible runtime, prepend its
absolute path to `AITER_CONFIG_GEMM_BF16`, preserving AITER's default and
model-specific tables after it. AITER merges colon-separated tables and gives
earlier rows precedence. Setting it to this file alone can remove unrelated
tuning entries. Set `AITER_LOG_TUNED_CONFIG=1` and verify that the intended
rows and FlyDSL kernels are selected before comparing performance.

```bash
export AITER_CONFIG_GEMM_BF16="$PWD/bf16_tuned_gemm.csv:${AITER_CONFIG_GEMM_BF16:-/path/to/aiter/configs/bf16_tuned_gemm.csv}"
export AITER_LOG_TUNED_CONFIG=1
```

Replace the fallback with the actual default table and append the applicable
`model_configs/*bf16_tuned_gemm.csv` files as required by the installed AITER.
Do not assume that another AITER version has the same kernel names or merge
behavior.

SHA-256:

```text
bfdd0b53a7212415becb7ff7f0a61e56822c2f53fa275638dc4a8f0faa56fd64  bf16_tuned_gemm.csv
```

## Source and validation boundary

Hyperloom selected recipe/content ID
`1d657b06b6a84c12ca19cb73ec66c8b76a477aee`; that ID is not a vLLM Git commit.
This feature branch reconstructs its six source patches and this table on the
exact tested PR base, `7011b883248a15a624a663e5b6e3ef8f9e6c7db3`. It does not
use the fork's newer `mistral5-nemochonk-gfx950` head. The three production
Python files retain the FINAL measurement-spec hashes:

```text
4b37d05234f849f3003c1454975d6f1072d25dd33ab6bbb9c6294310a0258f7a  vllm/model_executor/layers/fused_moe/experts/rocm_triton_mxfp4_moe.py
c999908ba0d6a79f70d7b91471c4acffc7cec91bd64990fdbf7fd5e591de30a5  vllm/models/mistral/mistral5/amd/gdp.py
9b7baaa60c5648837d0b1882650f087e7f361bc62f5da7638e4f3f40d4875018  vllm/models/mistral/mistral5/amd/sparse_mqa_triton.py
```

The campaign reported 597.4260 baseline and 848.6689 selected output tok/s
(+43.0411%), with an independent FINAL reproduction of 854.5645 output tok/s.
The raw SPEED-Bench fixture was 8k input, 1,024 output tokens, concurrency 8,
80 prompts, 16 warmups, seed 0. Hyperloom labelled its final primary point
`conc=1` because the custom workload defined no concurrency sweep; that label
must not be used to rewrite the underlying fixture.

FINAL request `b8c6a4fa-f724-5f49-8e1c-2182c6abfcb3` completed 80/80 benchmark
requests and 1,319/1,319 GSM8K questions with zero failures. GSM8K accuracy was
1,286/1,319 = 97.4981%, 0.1516 percentage points below the first-baseline
reference of 97.6497%, within the approved one-point limit.

After reconstructing the branch, the complete `tests/models/mistral/mistral5/amd`
ROCm test directory passed 93/93 on four MI350X devices using the serving
image's matching prebuilt vLLM extensions. This covers backend/configuration,
GDP, native MoE, and sparse-attention tests.
The stale `compute_log_decay` test was updated to call the recipe's replacement
`_fused_gate_outputs`; this test-only correction is not part of the measured
recipe. Ruff, compileall, and `git diff --check` passed. The complete branch,
including this added documentation/table, has **not** been rerun end-to-end.
Treat the campaign numbers as evidence for the reconstructed recipe, not as a
new benchmark of this Git commit. Production deployment needs separate review
and approval.

## Remaining optimization leads

The last bounded profile reported 99.4% GPU busy, 93.4% compute, and 6.0%
exposed communication. Leading mixed-step costs were `_expert_gemm` (22.9%),
another GEMM (15.6%), `aiter::cross_device_reduce_2stage` (10.5%), and
`_sparse_mqa` (7.2%). In decode, `_expert_gemm` was 24.2%. These are diagnostic
proportions, not promised gains.

The next experiments should target expert-GEMM tile/schedule tuning, sparse-MQA
and remaining GEMM shapes, and communication/fusion only with shape-complete
traces. Only 19% of kernel time had graph labels and shapes, and module
coverage was 0%; CUDA-graph replay attribution is incomplete in this PR. Any
candidate needs the same SPEED-Bench fixture, confirming retest, and full
GSM8K gate. Previous below-threshold MoE-swizzle and 384-KiB all-reduce/RMSNorm
experiments should not be retried unchanged or counted as improvements.
