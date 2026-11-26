# GestaltBench

**GestaltBench: Can Vision-Language Models Integrate Local Cues into Global Percepts?**

GestaltBench evaluates holistic perceptual organization (PO) in vision-language models (VLMs):
whether a model can integrate incomplete, transformed or embedded local cues into the
human-recognizable semantic target that an image is designed to convey. It contains
**3,613 images**: 2,813 images in **12 PO task families** grouped by four Gestalt-based
operations (reification, emergence, invariance, multistability) and an **800-image
Original Animals (OA) reference set**.

This repository contains the images, frozen target/alias annotations, the responses of the
11 evaluated VLMs, the scoring code that produces the recognition and auxiliary tables, the
three-prompt ablation, and the anonymized responses of the human reference study and the
CAPTCHA prototype.

## Contents

```text
data/
  images/<FAMILY>/<item_id>.<ext>   3,613 benchmark images (neutral file names)
  annotations.jsonl                 one record per image: target t_i, aliases A_i, family fields
  annotations.csv                   the same records in flat form
  families.csv                      family code, category, target type, construction route, size
results/
  model_outputs/<FAMILY>.csv        responses of 11 VLMs to "Describe the image in detail."
  scores/                           item-level scores, recognition table, auxiliary table
  prompt_ablation/                  responses and scores under three prompts (120 items, 10 VLMs)
human_study/                        human reference study and CAPTCHA prototype responses
scripts/
  gestalt_scoring.py                family-specific matching rules
  score.py                          rebuild item scores and the per-family tables
  score_ablation.py                 score the three-prompt ablation
  score_human_study.py              summarize the human study and the CAPTCHA prototype
  run_model.py                      query a new model through an OpenAI-compatible endpoint
```

## Task families

| Category | Code | Family | Target type | Route | Items |
|---|---|---|---|---|---:|
| Reification | R-FSPO | Font Secondary Parts Occlusion | Rendered phrase | R2 | 105 |
| | R-CCE | Composite Characters Easy | Chinese idiom (single fused glyph) | R4 | 99 |
| | R-CCH | Composite Characters Hard | Chinese idiom (single fused glyph) | R4 | 39 |
| Emergence | E-ACT | ASCII Code Transformation | Animal category | R1 | 321 |
| | E-BWSE | Black-White Spot Enhancement | Animal category | R1 | 306 |
| | E-CBS | Color Blindness Simulation | Digit, letter, word, or object | R4 | 117 |
| | E-DSV | Different Shadow Variations | Chinese idiom (100) or English phrase (100) | R2 | 200 |
| Invariance | I-CCM | Composite Characters Mirrored | Chinese phrase (107) or English sentence (107) | R2 | 214 |
| | I-AP | Abstract Portraits | Person identity | R4 | 328 |
| Multistability | M-THW | Text Hiding Words | English word (20 words) | R3 | 394 |
| | M-THP | Text Hiding Phrases | English phrase (114 phrases) | R3 | 114 |
| | M-HAI | Hidden Animal Images | Animal category (12 templates × 16 scenes × 3 blend levels) | R3 | 576 |
| Reference | OA | Original Animals | Animal category (19 categories) | – | 800 |

Construction routes: R1 inherited transformation of OA photographs, R2 scripted construction,
R3 template-conditioned diffusion (ControlNet with Illusion Diffusion), R4 collection and curation.
E-ACT and E-BWSE re-encode OA photographs; each of their records stores the matched
`oa_source_id`.

## Annotation format

Each line of `data/annotations.jsonl` is one image:

```json
{"item_id": "E-DSV-0101", "family": "E-DSV", "category": "Emergence", "language": "en",
 "image": "images/E-DSV/E-DSV-0101.png", "target": "break the ice", "aliases": [],
 "foreground": "break", "shadow": "the ice"}
```

| Field | Meaning |
|---|---|
| `target` | canonical semantic target t_i (word, phrase, idiom, identity, digit string or animal category) |
| `aliases` | accepted aliases A_i (singular/plural and Chinese/English names for animals; documented name variants and transliterations for identities) |
| `language` | `zh` or `en` script of the target (E-DSV and I-CCM contain both) |
| `oa_source_id` | E-ACT / E-BWSE: the OA photograph the image was derived from |
| `foreground`, `shadow` | E-DSV: the two target segments |
| `answer_type`, `match_groups` | E-CBS: `digit`, `letter`, `word` or `object`; for object targets, the English keyword groups that must all be named |
| `template_id`, `scene`, `blend_level` | M-HAI: animal template, carrier scene, blending level (1, 3, 5) |

Targets and aliases were fixed before evaluation; no alias was added from model outputs.

## Evaluation protocol

Every item is presented once with the single instruction `Describe the image in detail.`
(temperature 0.2, at most 1,024 output tokens, no demonstrations, retries, voting or tools).
A response is normalized (Unicode NFKC, case, whitespace, quotes) and matched against
{t_i} ∪ A_i:

| Family | Recognition rule |
|---|---|
| OA, E-ACT, E-BWSE, M-HAI | target or alias appears as a complete word (Chinese aliases as substrings) |
| R-FSPO, R-CCE, R-CCH, I-CCM (zh) | all target characters appear, regardless of order |
| E-DSV (zh) | all foreground and shadow characters appear |
| E-DSV (en), I-CCM (en) | the complete phrase / sentence appears as a contiguous token sequence |
| E-CBS | digits: the number appears in a pattern-recognition context; letters and words: reported as text (quoted, bold, or after *reads/spells/letters*); objects: every keyword group is named |
| I-AP | an identity alias matches on name boundaries |
| M-THW, M-THP | the response reports explicit candidate text that equals the target |

Partial recognition receives no credit. The family score is
S_f = 100 / N_f · Σ r_i over all N_f items of the family; API errors, refusals and empty
responses score 0. `Mean12` is the unweighted mean over the 12 PO families; OA is reported
separately. `MeanAB` is the mean of E-ACT and E-BWSE, which share their targets with OA.

Auxiliary diagnostics (not part of `Mean12`):

* **PDC** (E-ACT, E-BWSE): mean of token-set Jaccard, word-frequency cosine and normalized
  character-level Levenshtein similarity between a model's response to the transformed image
  and the same model's response to the matched OA photograph.
* **Char-F1** (I-CCM, Chinese subset): F1 between the sets of distinct Chinese characters in the
  full response and in the target, ignoring order and repetition.

## Reproducing the tables

Requires Python ≥ 3.9 and no third-party packages; `rapidfuzz` is used for Levenshtein
distance when installed (otherwise a slower pure-Python fallback runs).

```bash
pip install rapidfuzz          # optional, speeds up PDC
python scripts/score.py        # writes results/scores/
python scripts/score_ablation.py
```

`results/scores/item_scores.csv` lists the binary score of every (item, model) pair, so any
aggregate can be recomputed or re-sliced.

### Target recognition (%)

| Model | FSPO | CCE | CCH | ACT | BWSE | CBS | DSV | CCM | AP | THW | THP | HAI | OA | MeanAB | Mean12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-4o | 0.00 | 0.00 | 0.00 | 50.47 | 84.31 | 37.61 | 18.00 | 50.00 | 0.61 | 4.57 | 7.89 | 1.56 | 83.00 | 67.39 | 21.25 |
| GPT-5.1 | 0.00 | 0.00 | 0.00 | 47.66 | 86.27 | 37.61 | 23.00 | 50.00 | 0.61 | 4.31 | 11.40 | 1.39 | 82.25 | 66.97 | 21.86 |
| GPT-5.5 | 0.95 | 0.00 | 0.00 | 0.93 | 73.86 | 24.79 | 28.00 | 49.07 | 7.01 | 2.03 | 0.88 | 1.39 | 83.38 | 37.40 | 15.74 |
| Gemini-2.5-Flash | 40.95 | 0.00 | 0.00 | 4.98 | 80.72 | 18.80 | 28.50 | 34.11 | 12.80 | 6.35 | 16.67 | 2.95 | 82.38 | 42.85 | 20.57 |
| Gemini-2.5-Pro | 60.00 | 1.01 | 2.56 | 4.67 | 81.05 | 19.66 | 21.00 | 0.00 | 15.55 | 7.11 | 15.79 | 5.03 | 83.38 | 42.86 | 19.45 |
| Gemini-3.5-Flash | 78.10 | 1.01 | 7.69 | 0.00 | 83.66 | 39.32 | 13.50 | 0.93 | 16.77 | 8.38 | 14.04 | 2.95 | 81.38 | 41.83 | 22.19 |
| Qwen3.7-Plus | 74.29 | 0.00 | 2.56 | 0.00 | 78.76 | 24.79 | 72.50 | 50.47 | 11.28 | 4.57 | 5.26 | 0.69 | 82.75 | 39.38 | 27.10 |
| GLM-5V-Turbo | 60.00 | 0.00 | 0.00 | 0.00 | 89.54 | 38.46 | 71.00 | 78.50 | 11.28 | 4.31 | 2.63 | 2.95 | 84.88 | 44.77 | 29.89 |
| Llama-4-Maverick | 0.00 | 0.00 | 0.00 | 21.81 | 71.24 | 5.98 | 12.50 | 3.74 | 3.66 | 3.30 | 17.54 | 1.56 | 79.75 | 46.52 | 11.78 |
| LLaVA-Next-110B | 0.00 | 0.00 | 0.00 | 38.01 | 69.93 | 10.26 | 8.00 | 0.00 | 0.91 | 4.06 | 17.54 | 2.43 | 77.38 | 53.97 | 12.60 |
| Mistral-Large-3 | 0.00 | 0.00 | 0.00 | 0.00 | 53.59 | 8.55 | 10.50 | 2.80 | 0.91 | 1.27 | 0.00 | 3.13 | 79.75 | 26.80 | 6.73 |

### Auxiliary diagnostics

| Model | ACT PDC | BWSE PDC | CCM Char-F1 |
|---|---:|---:|---:|
| GPT-4o | 0.367 | 0.430 | 0.047 |
| GPT-5.1 | 0.363 | 0.401 | 0.105 |
| GPT-5.5 | 0.363 | 0.433 | 0.089 |
| Gemini-2.5-Flash | 0.376 | 0.456 | 0.235 |
| Gemini-2.5-Pro | 0.400 | 0.464 | 0.252 |
| Gemini-3.5-Flash | 0.331 | 0.421 | 0.126 |
| Qwen3.7-Plus | 0.327 | 0.434 | 0.351 |
| GLM-5V-Turbo | 0.273 | 0.406 | 0.931 |
| Llama-4-Maverick | 0.378 | 0.464 | 0.036 |
| LLaVA-Next-110B | 0.382 | 0.430 | 0.033 |
| Mistral-Large-3 | 0.311 | 0.420 | 0.150 |

## Three-prompt ablation

`results/prompt_ablation/` holds the responses of 10 VLMs (all evaluated models except
LLaVA-Next-110B) on 120 sampled items under three prompts (`prompts.csv`):

* `open_ended`: the main-benchmark instruction;
* `target_type`: the instruction plus the answer type of the family (animal, character, person, phrase, word, text or number);
* `strong_recovery`: an explicit request to recover a hidden target rather than describe the carrier.

`python scripts/score_ablation.py` writes `summary.csv` with recognition and, for M-THW /
M-THP, explicit-text detection per condition, family and model.

## Human reference study and CAPTCHA prototype

`human_study/` contains the responses collected with the survey used in Sections 5.5 and 6.
Personal attributes (age, gender, education, languages, vision and health information,
timestamps and participant codes) have been removed; respondents are labelled `H01`–`H09`
or by model name.

| File | Content |
|---|---|
| `respondents.csv` | form (A/B), interface language, attention-check result, `included` flag, server totals |
| `open_responses.csv` | every free-form answer (60 questions + 2 attention checks per respondent) |
| `open_family_scores.csv` | correct answers per family as scored by the survey server |
| `captcha_responses.csv` | the 16 selection challenges: prompt, selected tiles, number of positives, exact-set correctness |

Nine people submitted the survey; seven passed both attention checks and form the reported
reference (`included = 1`). Three VLMs (GPT-5.5, Qwen3.7-Plus, GLM-5V-Turbo) answered form B
and the 16 challenges through the same interface; an additional Qwen-VL-Max run on form A is
kept for completeness and is not part of the reported results.

```bash
python scripts/score_human_study.py
```

prints the human accuracy per family, the matched-form comparison, and the CAPTCHA exact-set
accuracy and Human–VLM gap per family.

## Evaluating a new model

```bash
export GB_API_KEY=...
python scripts/run_model.py --base-url https://<endpoint>/v1 --model <model-id> --name MyModel --out my_runs/
python scripts/score.py --outputs my_runs/ --out my_runs/scores/
```

`run_model.py` uses the same instruction and decoding settings as the paper and writes
responses in the format of `results/model_outputs/`.

## Data use

The images are released for research on perceptual organization and model evaluation.
Source images of the collected families (R-CCE, R-CCH, E-CBS, I-AP) and the text images used
by the scripted families were gathered from publicly available online material; OA photographs
come from a public animal-image collection. Rights in third-party images remain with their
owners, and the code license below does not grant rights to the images. I-AP contains stylized
portraits of public figures; do not use the data to identify, profile or make inferences about
individuals. Image metadata has been removed.

## License

Code is released under the Apache License 2.0 (see `LICENSE`).
