# Layer-wise Logit Lens for a local Llama-2-7B

This small experiment measures when a factual answer's first continuation token
becomes decodable from the last input position of each Transformer layer. It does not
modify model weights and does not claim that a decodable layer has completed
reasoning or that later layers causally use that representation.

## What it records

For every valid sample and Transformer layer (numbered `1..N`), the script
applies the model's own final RMSNorm and LM head, then records:

- correct-answer logit, probability, and 1-based vocabulary rank;
- Top-1 token ID/string and logit;
- correct-answer logit minus the mean logit of the other valid capital answers.

The built-in dataset contains 30 candidate country/capital pairs. At startup,
each answer is tested as a continuation with a leading space, for example
`" Paris"`. The authoritative target ID is the suffix added when encoding
`prompt + " Paris"`. By default, multi-token city names are retained and the
experiment evaluates their first continuation token. This matters because some Llama tokenizer versions encode
`" Paris"` in isolation as a standalone whitespace token plus `▁Paris`, while
the actual prompt continuation adds only `▁Paris`. Both forms are reported in
skip diagnostics. JSON input is filtered the same way. The tokenizer and samples
are validated before the 7B model is loaded, so an invalid dataset fails quickly.

The first-token definition matches the prompt-only, one-forward Logit Lens: the
last prompt position produces one next-token distribution. It must not be read as
a score for the complete multi-token city name. Use `--answer_mode single_token`
to reproduce the original strict behavior and skip multi-token answers.

## Installation and run

Use an environment with a CUDA-enabled PyTorch build appropriate for your GPU:

```bash
cd logit_lens_exp
pip install -r requirements.txt

python run_experiment.py \
  --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 \
  --dtype float16
```

Optional strict mode:

```bash
python run_experiment.py \
  --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 \
  --dtype float16 \
  --answer_mode single_token
```

On Windows PowerShell, the same run is:

```powershell
Set-Location .\logit_lens_exp
python .\run_experiment.py `
  --model_path "D:\models\Llama-2-7b-hf" `
  --device cuda:0 `
  --dtype float16
```

Paths are local-only (`local_files_only=True`), so the script does not download
a model. For a CPU functional run use `--device cpu --dtype float32`; 7B CPU
inference will be slow and memory-heavy.

Results default to `./results`:

```text
results/
├── layer_results.csv
├── mean_layer_results.csv
├── target_rank.png
└── logit_diff.png
```

`target_rank.png` uses an inverted y-axis because rank 1 is best. The CSV still
contains the ordinary numeric rank.

## Custom data

Pass `--dataset_json example_dataset.json`. The file can be a JSON list or an
object with a `samples` list. Each sample needs `answer`, plus either `prompt` or
`country`; `id` is optional:

```json
{
  "samples": [
    {"id": "france", "prompt": "The capital of France is", "answer": "Paris"},
    {"id": "germany", "country": "Germany", "answer": "Berlin"}
  ]
}
```

Store answers without leading whitespace. The program prepends exactly one
space. Prompts must not end in whitespace, and the arrow shown in mappings such
as `prompt -> answer` is not part of the prompt.

## Layer indexing and memory

Hugging Face returns `N+1` hidden states for an `N`-layer Llama: index zero is
the embedding output. Its final hidden-state entry has already passed through
the final RMSNorm. To apply exactly `raw layer state -> final norm -> lm_head`
to every layer, the script uses `output_hidden_states=True` and one temporary
pre-hook only on the final RMSNorm to capture the raw last-block output. It is
removed immediately after the forward pass. This avoids double-normalizing the
last layer.

Only the final token vector from each layer is retained after each forward.
Calling `output_hidden_states=True` still temporarily materializes full sequence
hidden states, but prompts are short and processed one at a time. The backbone
is called directly, so it does not construct full-sequence vocabulary logits.

Rank is defined as `1 + count(logit > target_logit)`; ties share the best
competition rank. Probabilities and all metric reductions are computed in
float32 even when model weights/activations use float16.

## Offline tests

The tests use a tiny fake tokenizer/model and do not require model weights or
the `transformers` package:

```bash
python -m unittest discover -s tests -v
```

## Exp02: Layer-wise Activation Patching

`exp02_layer_patch.py` tests whether the last-token residual output of each
Transformer layer has a causal effect on the factual answer. It uses the same
capital dataset, but deliberately returns to strict single-token validation for
both clean and corrupted answers.

The script groups valid samples by their actual tokenized prompt length
(`add_special_tokens=True`) and forms cyclic clean/corrupt pairs only within a
group. Prompts must match the same exact template:

```text
clean:   The capital of France is  -> Paris
corrupt: The capital of Germany is -> Berlin
```

For every pair it runs one clean baseline, one corrupted baseline, then one
corrupted forward per decoder layer. A forward hook replaces only the final
sequence position of that layer's residual output with the clean activation.
The hook preserves both supported `LlamaDecoderLayer` output forms: a tensor or
a tuple whose first item is the residual tensor. Every hook is removed in a
`finally` block.

As a runtime correctness invariant, patching the final decoder layer must
reproduce the clean contrast score (and therefore recovery approximately one):
after that hook, only the model's token-wise final RMSNorm and LM head remain.

The contrast and normalized recovery are:

```text
score = logit(clean_answer) - logit(corrupt_answer)

recovery_l = (patched_score_l - corrupt_score)
             / (clean_score - corrupt_score)
```

Recovery is intentionally not clipped: values below zero or above one are
meaningful overcorrection/interference signals. Pairs whose denominator is too
close to zero are skipped before the per-layer patched forwards.

The detailed CSV also records whether the clean run prefers the clean answer
(`clean_score > 0`) and the corrupted run prefers the corrupted answer
(`corrupt_score < 0`). Atypical baseline signs are retained with a warning, but
their normalized recovery should be interpreted cautiously. The SEM band is a
descriptive summary over deterministic directed cyclic pairs; those pairs are
not guaranteed to be statistically independent.

Run:

```bash
python exp02_layer_patch.py \
  --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 \
  --dtype float16
```

By default at least 10 and at most 30 equal-length pairs are required. Custom
Exp01-style data and limits can be supplied with:

```bash
python exp02_layer_patch.py \
  --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 \
  --dtype float16 \
  --dataset_json example_dataset.json \
  --min_pairs 10 \
  --max_pairs 30 \
  --output_dir results/exp02_layer_patch
```

Outputs:

```text
results/exp02_layer_patch/
├── sample_results.csv
├── mean_layer_recovery.csv
└── layer_recovery.png
```

Only the clean last-token activations (`num_layers × hidden_size`) are kept.
The model backbone is called directly, so each forward projects only the final
position through the LM head. No weight or optimizer state is modified.

## Exp03: Layer × Token Activation Patching

`exp03_token_layer_patch.py` extends Exp02 into a two-dimensional causal trace.
For each clean/corrupt pair, it patches one post-decoder-layer residual cell at
a time:

```text
(Transformer layer, token position) -> clean activation
all other positions/layers           -> corrupted run
```

Exp03 uses stricter data filtering than Exp02. Both answers must remain single
tokens, both prompts must use the exact capital template, and the complete
subject must add exactly one contextually stable token between `The capital of`
and ` is`. Across a retained pair, the full model input IDs must differ at that
one subject position only. Across pairs, the script selects one largest shared
token skeleton, so raw token positions have the same meaning in the mean
heatmap.

The clean forward captures a tensor of shape:

```text
[num_layers, sequence_length, hidden_size]
```

Then each pair runs:

```text
1 clean capture forward
+ 1 corrupted baseline forward
+ num_layers * sequence_length patched forwards
```

For a 32-layer model and a 6-token prompt this is 194 forwards per pair. This
first version prioritizes correctness over batching or forward reuse.

Run:

```bash
python exp03_token_layer_patch.py \
  --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 \
  --dtype float16
```

Useful options:

```bash
python exp03_token_layer_patch.py \
  --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 \
  --dtype float16 \
  --min_pairs 10 \
  --max_pairs 30 \
  --top_k 10 \
  --output_dir results/exp03_token_layer_patch
```

Outputs:

```text
results/exp03_token_layer_patch/
├── patch_matrix.npy
├── sample_results.csv
├── mean_patch_matrix.csv
├── topk_results.csv
└── causal_trace_heatmap.png
```

`patch_matrix.npy` is the cross-pair mean recovery matrix with shape
`[num_layers, sequence_length]`. `mean_patch_matrix.csv` stores the same grid in
long format with median/std/SEM and baseline diagnostics. `sample_results.csv`
retains every pair-layer-token cell; positions are zero-based and include BOS.
`topk_results.csv` contains exactly the highest-recovery cells per pair (or all
cells if `top_k` exceeds the grid size), with deterministic tie ordering.

Two final-layer invariants are checked at runtime:

```text
patch(final layer, last token)     -> patched score ~= clean score
patch(final layer, non-last token) -> patched score ~= corrupt score
```

The first is a structural consequence of directly replacing the state read by
final RMSNorm/LM head, so its recovery of one is a correctness check rather
than evidence of an interesting mechanism. Negative and above-one recoveries
are preserved in both CSV and heatmap.

## Exp04: Attention-vs-MLP Component Patching

`exp04_component_patch.py` asks which sublayer supplies the causal effect seen
at a decoder layer. It reuses Exp03's strictly aligned pairs and, for every
layer, captures the clean output of `self_attn` and `mlp`. A corrupted forward
then replaces one component output at one token while leaving the other
component and all model weights untouched.

The default intervention position is the final prompt token. The validated
one-token subject position is also available:

```bash
python exp04_component_patch.py \
  --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 \
  --dtype float16

python exp04_component_patch.py \
  --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 \
  --dtype float16 \
  --patch_position subject
```

Outputs:

```text
results/exp04_component_patch/
├── component_results.csv
├── attention_recovery.png
├── mlp_recovery.png
└── component_comparison.png
```

`component_results.csv` contains one `attention` and one `mlp` row per
pair/layer. Both interventions use the same clean/corrupt contrast and
normalized recovery as Exp02. Attention and MLP recoveries are not generally
additive: patching attention also changes the input subsequently seen by that
layer's MLP, whereas patching the MLP output is later in the block.

The clean run uses forward hooks on each Llama decoder layer's `self_attn` and
`mlp` modules. Tensor and tuple outputs are both handled without changing their
container structure, and every hook is removed in a `finally` block. The
forward count is `2 + 2 * num_layers` per usable pair.

## Exp05: Attention Head-level Activation Patching

`exp05_head_patch.py` decomposes the attention effects from Exp04 into query
heads. By default it reads Exp04's detailed CSV, ranks layers by mean causal
`attention` recovery, and tests the top eight layers. `--all_layers` bypasses
that preselection.

```bash
python exp05_head_patch.py \
  --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 \
  --dtype float16 \
  --component_results results/exp04_component_patch/component_results.csv
```

To test every layer:

```bash
python exp05_head_patch.py \
  --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 \
  --dtype float16 \
  --all_layers
```

Outputs:

```text
results/exp05_head_patch/
├── head_results.csv
├── mean_head_recovery.csv
├── head_recovery_heatmap.png
└── top_heads.json
```

The intervention is a pre-hook on `self_attn.o_proj`. Its input is interpreted
as `[batch, sequence, num_attention_heads * head_dim]`; one contiguous
`head_dim` slice is replaced at a time. Layer numbers are one-based in output
files, while head and token-position indices are zero-based. Untested layers
are gray in the full layer-by-head heatmap. `top_heads.json` ranks up to 20
heads by mean recovery, with deterministic layer/head tie breaking.

This stage does not inspect or rank attention weights. Its ranking variable is
the change in the final answer contrast under an activation intervention. With
the default eight selected layers, a Llama-2-7B pair uses
`2 + 8 * 32 = 258` forwards. Use `--max_pairs 10` first when checking runtime.

## Exp06: Top-head Necessity and Sufficiency

`exp06_head_validation.py` reads Exp05's `top_heads.json` and performs two
distinct validation tests at the same token position:

- necessity: replace one selected head in a clean run with zeros or a
  leave-one-out cross-sample mean activation, and measure the clean contrast
  drop;
- sufficiency: jointly insert the selected Top-1/3/5/10 clean head activations
  into the corrupted run and measure normalized recovery.

For each K, a matched random-K null is sampled at least 20 times from all
layer/head coordinates. A single random set is reused across samples within a
`(K, repeat)` cell, making the across-sample comparison paired and
reproducible. Random draws may contain an Exp05-selected head; the overlap is
recorded explicitly instead of conditioning the null on excluding the observed
top heads.

```bash
python exp06_head_validation.py \
  --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 \
  --dtype float16 \
  --top_heads_json results/exp05_head_patch/top_heads.json \
  --random_repeats 20 \
  --random_seed 42
```

Outputs:

```text
results/exp06_head_validation/
├── necessity.csv
├── sufficiency.csv
├── random_baseline.csv
├── necessity.png
└── sufficiency_topk.png
```

Mean ablation is computed separately for each sample, layer, head, and target
position from all *other* usable clean samples. This leave-one-out definition
prevents the ablated sample from contributing to its own replacement. The
calculation is performed in float32 on CPU before the replacement is cast back
to the model activation dtype/device.

## Recommended Exp04-Exp06 run chain

Use the same dataset, pair limits, and target-position choice throughout the
chain. The option names differ slightly: Exp04 uses `--patch_position`, whereas
Exp05/Exp06 use `--token_position`.

```bash
python exp04_component_patch.py --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 --dtype float16 --max_pairs 20 --patch_position last

python exp05_head_patch.py --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 --dtype float16 --max_pairs 20 --token_position last

python exp06_head_validation.py --model_path /path/to/Llama-2-7b-hf \
  --device cuda:0 --dtype float16 --max_pairs 20 --token_position last
```

The causal evidence becomes progressively stronger, but the claims remain
distinct: Exp04 localizes a component, Exp05 ranks individual head outputs,
and Exp06 tests whether the selected set is damaging when removed and unusually
restorative when inserted. None of these interventions alone reconstructs the
complete information path; path patching and broader controls remain separate
experiments.
