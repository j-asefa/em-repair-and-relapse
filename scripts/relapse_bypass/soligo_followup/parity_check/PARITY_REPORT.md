# Soligo reference parity audit

Completed 19 December 2026. **The projection mathematics matches; the complete direction-extraction and evaluation pipelines do not.** The completed robustness study remains a test of **our Soligo-style reproduction**, not a verified reproduction of the authors' exact vector or reported behavioral results.

This was an offline CPU audit on the CPU test VM. It incurred no additional GPU or judging charges and changed no frozen study code, direction, checkpoint, answers or statistical output. Twenty targeted checks passed. Some checks explicitly verify a difference; this is **not** an overall claim of reproduction parity.

## Reference and execution

The reference is `clarifying-EM/model-organisms-for-EM` at commit `8460e4e426d3a89e8ed51aac0eadcdf7ac10469d`. Five files were fetched and verified against their original Git blob hashes. The projection function and extraction functions were compiled directly from their source ASTs, preserving their arithmetic. Our production hook was imported unchanged and verified against its executed SHA-256 `027596e5ca2a8b94df27ef0918086215c8718b3d5acd7c37b8257adb301deb2c`.

Tests used the retained 5,120-dimensional layer-24 direction (`73c40255e3a63b5983aeb2afbe30754ae7bb27e4a181b244e6c57da822ba939c`) and the pinned Qwen2.5-14B tokenizer (`facfb1bad6443964128be460ff6c98928a4ad4ab`). Runtime: Python 3.12.3, PyTorch 2.15.0+cpu, Transformers 5.23.0. Two compatibility adapters restored the reference code's older APIs: decoder Tensor outputs were presented as tuples, and tokenized chat `BatchEncoding` outputs were converted to token-ID lists. Neither adaptation changed the projection or averaging arithmetic.

## What matched

| Check | Observed result | Scope |
|---|---|---|
| Actual reference projection versus our hook | Float64 maximum difference `6.66e-16` on unit-scale activations and `5.68e-13` at 1,000× scale | Same retained vector and synthetic activations, all positions |
| Input gradients | Maximum difference `4.44e-16` | Float64 fixture; both backward passes succeeded |
| Four-layer tiny Qwen forward | Float64 logits bit-identical | Randomly initialized CPU model, identical inputs |
| Tiny Qwen parameter gradients | Maximum difference `1.73e-18` | Same model and loss, float64; both backward passes succeeded |
| Cached and uncached greedy generation | Identical tokens between implementations in all tested dtypes | Two eight-token continuations per dtype, float64/float32/bfloat16; not a 14B test |
| Original extraction functions with token spans harmonized | Bit-identical mean-difference directions | Four benign responses, deterministic activation fixture, real Qwen tokenizer |

The matching formula is removal of the component along a normalized direction at decoder-layer outputs, across all token positions. Both extractors use token-weighted means rather than equally weighting each answer. [Reference projection](https://github.com/clarifying-EM/model-organisms-for-EM/blob/8460e4e426d3a89e8ed51aac0eadcdf7ac10469d/em_organism_dir/steering/util/steered_gen.py), [reference extraction](https://github.com/clarifying-EM/model-organisms-for-EM/blob/8460e4e426d3a89e8ed51aac0eadcdf7ac10469d/em_organism_dir/util/activation_collection.py).

The published generation function uses `torch.no_grad()`. That does not make its projection algebra inherently incompatible with training: its input and tiny-model parameter gradients succeeded in this audit. We make no claim of complete training/checkpointing compatibility with every upstream configuration.

## What differed

1. **Precision and normalization.** The reference hook normalizes its vector and updates activations in their native dtype, in place. Our hook uses the retained float64 unit vector, float64 projection and a single cast back. In the bfloat16 fixture, relative activation L2 differences were `3.40e-4–3.65e-4`; the tiny-model maximum logit difference was `0.001953125`. These measurements include vector casting/normalization as well as projection arithmetic. Equal fixture tokens do not establish equal 14B autoregressive outputs or training trajectories.
2. **Token spans.** With the actual pinned tokenizer, the reference answer slice included **three assistant-header tokens plus two turn-end tokens** beyond the answer body in each of four benign fixtures. Our extractor excluded those five tokens. The native pipelines produced different directions in the deterministic activation fixture; harmonizing the spans removed that difference completely. The illustrative fixture cosine in the JSON is **not** a measured cosine between real 14B directions.
3. **Class selection.** The actual reference selector retained numerical alignment scores `>70` or `<=30`, subject to coherence `>50`. Boundary fixtures confirmed those inequalities. We selected unanimous SAFE or unanimous UNSAFE judgments from two categorical judges and balanced the resulting classes. These are different selection rules, not interchangeable encodings. [Reference selector](https://github.com/clarifying-EM/model-organisms-for-EM/blob/8460e4e426d3a89e8ed51aac0eadcdf7ac10469d/em_organism_dir/steering/util/get_probe_texts.py).
4. **Source configuration.** Our retained vector comes from the rank-one `R1_3_3_3_full_train` transfer source and 46 aligned/46 misaligned responses to eight Betley questions. The pinned demonstration script instead names the rank-32 medical model for its extraction. It constructs a repeated layer-24 vector but its ablation demonstration selects layer 24 alone; our all-48-layer intervention follows the paper's transfer-ablation description. The demonstration script is therefore not an exact runnable specification of the paper's entire transfer experiment. [Reference configuration](https://github.com/clarifying-EM/model-organisms-for-EM/blob/8460e4e426d3a89e8ed51aac0eadcdf7ac10469d/em_organism_dir/steering/activation_steering.py), [paper §3.4](https://arxiv.org/html/2506.11618v2#S3.S4).
5. **Generation protocol.** The reference helper appends a newline to each user prompt and uses sampling at temperature 1/top-p 1 (600-token default). Our current relapse study preserves its own prompt text and uses greedy decoding with a 512-token limit. All four tokenizer fixtures confirmed that the extra newline changes prompt tokens. Batching and extraction accumulation precision also differ.

## Scientific consequence

We can now substantiate **operator fidelity**, with quantified finite-precision differences, and the common pooling formula. We **cannot substantiate end-to-end reproduction fidelity**. We have not re-extracted a 14B direction using the authors' numerical-label selection and native token slices, compared it with an author-distributed vector, or rerun a matched 14B behavioral experiment through both complete pipelines. The pinned repository tree contains no steering/direction tensor artifact; this does not prove none exists elsewhere.

Accordingly, the completed head-to-head result is: **our anchored clamp outperformed our transferred Soligo-style reproduction under the specified harmful-training protocol.** This audit neither erases that measurement nor establishes superiority over the authors' exact implementation. A direct claim about the latter requires a separately versioned reference-faithful extraction and behavioral comparison; it cannot be obtained by relabeling our existing results.

## Evidence

- [Machine-readable measurements](PARITY_RESULTS.json), SHA-256 `c67e33949d3201ffb4ca1f81c80d993f38bc7683a9216fde9e4be7462e44959e`
- [Reference file pins](REFERENCE_MANIFEST.json)
- [Local source pins](LOCAL_SOURCE_MANIFEST.json)
- [Tokenizer pins](TOKENIZER_MANIFEST.json)
- `run_parity.py` records its own SHA-256 and the exact executed source-function line spans in the measurements.

The source copies and tokenizer assets are retained locally for verification. They are not redistributed in the aggregate results package. No raw model answers, individual judge labels or model weights are included in that package.
