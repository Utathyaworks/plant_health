# AyurVQA

A multilingual visual question answering benchmark on Ayurvedic medicinal plants. Questions ask about plant identity, Ayurvedic properties (rasa, guṇa, vīrya, vipāka, doṣa effects), therapeutic use and disease reasoning, from plant photographs, in **English, Hindi, Bengali and Assamese**.

> **Not for clinical use.** This is a research benchmark. Nothing here is medical advice; do not use it for diagnosis or treatment.

## Data

| Split | Items | Questions | Plants | Notes |
|---|---|---|---|---|
| `train` | 38,750 | 9,689 | training plants | |
| `test` | 14,258 | 3,565 | 206 held-out plants | 1,672 items (418 questions) marked `hard: true` |

Each question appears in four languages (one item per language). The split is by plant: no test plant appears in any training item.

**Download.** The data (questions, 2,919 photos, photo credits) is on Hugging Face: https://huggingface.co/datasets/REPO_ID

```python
from huggingface_hub import snapshot_download
root = snapshot_download("REPO_ID", repo_type="dataset")   # data/train.jsonl, data/test.jsonl, images/, data/image_credits.csv
```

**Item format**

```json
{"id": "N1-discrim-P001-katu-en", "question_id": "N1-discrim-P001-katu", "lang": "en",
 "area": "B", "task": "discrim", "task_name": "Relation discrimination", "modality": "image_to_text",
 "images": ["images/P001/P001-09.jpg"],
 "question": "In Ayurveda, the plant shown in the image is described as Kaṭu. Is Kaṭu recorded as its rasa, its vipāka, or both?",
 "options": {"A": "Both rasa and vipāka", "B": "Vipāka only", "C": "Rasa only", "D": "Not sure"},
 "answer": "A", "level": "C1", "chance": 0.3333, "split": "train", "hard": false,
 "question_named": "...", "options_named": {"...": "..."}}
```

- `area`: A identification, B properties, C therapeutic use, D disease reasoning, F verification.
- `level`: C1 retrieves one relation, C2 composes two, C3 compares plants (similar species, odd one out, shared condition), C4 verifies a claim.
- `question_named` / `options_named` (when present): the same question with the plant's name written instead of the photo, for photo-versus-name comparisons.
- `hard`: test items on rare or look-alike plants combined with the harder question types.

## Results (paper draft)

Zero-shot accuracy (%), photo condition, Qwen2.5-VL-3B best. 95% bootstrap intervals in brackets. These numbers are from the paper draft and will be recomputed on the released test split.

| Model | Test | Hard | English | Hindi | Bengali | Assamese |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B | **38.1** [36.9, 39.3] | 25.7 [22.8, 29.1] | **43.9** | **38.1** | **36.4** | **33.9** |
| Qwen3-VL-2B* | 34.3 [33.1, 35.4] | **26.1** [23.3, 29.4] | 40.7 | 34.7 | 30.5 | 31.3 |
| MedGemma-4B | 33.7 [32.3, 34.9] | 19.5 [16.3, 22.7] | 35.6 | 33.1 | 32.9 | 33.0 |
| InternVL3-1B | 27.9 [27.0, 28.8] | 21.0 [18.9, 23.0] | 31.5 | 30.3 | 26.3 | 23.6 |
| SmolVLM2-2.2B* | 23.4 [22.5, 24.2] | 20.2 [18.1, 22.3] | 28.3 | 28.8 | 18.2 | 18.3 |

\* Replies without an option letter scored by the highest first-token option probability.

**Test-time methods and post-training** (Qwen2.5-VL-3B, 3,564 property-direction test questions)

| Method | Accuracy |
|---|---|
| Zero-shot | 41.2 |
| Chain-of-thought | 35.3 |
| Self-consistency (8 samples) | 38.9 |
| Translate to English | 35.2 |
| SFT with relatives' soft targets | **46.2** [43.4, 49.2] |
| Plain LoRA SFT, GRPO, DAPO, DPO, knowledge-reconstruction SFT → GRPO | running |

**Internal layers** (Qwen2.5-VL-3B, test). The answer forms late: layers 0–27 are at chance, accuracy rises from layer 28 and peaks at layer 35 (38.6). Correct answers settle earlier (median layer 31 of 36) than wrong ones (34).

| Readout | Accuracy |
|---|---|
| Final layer | 38.1 |
| DoLa | 33.4 |
| VCD | 38.2 |
| Layer trajectory | 37.9 |
| Learned layer ensemble | 35.0 |
| Consensus over the four language versions | 39.2 |

## Method ideas tested in synthetic mocks

`mocks/` holds small numpy simulations used to screen method ideas before GPU runs (synthetic taxonomy worlds, not AyurVQA data). Each file states its world, arms and a success criterion fixed before running; outputs are in `mocks/outputs/`. 95% paired intervals over seeds.

| Mock | Idea | Result |
|---|---|---|
| 21 | Field-aware relatives' reward in GRPO (KUGPO) | did not meet criterion; +1.2 over utility SFT (n.s.) |
| 22 | SFT → GRPO with field-aware relatives' reward | +1.26 over gold SFT, +0.29 over SFT → GRPO (n.s.); criterion not met |
| 23 | Consistency RL on unlabelled photos | ties pseudo-label SFT (−0.22); criterion not met |
| 24 | Leave-one-out relatives as soft SFT targets (shrinkage) | +0.25 to +0.44 over SFT; shuffled taxonomy gives no gain |
| 25 | Recognise-then-recall (group recognition, then group facts) | +5.95 over SFT, +0.91 over retrieval |
| 26 | Placement-grounded fine-tuning with counterfactual placements (PGFT) | +2.26 over the best SFT variant given the same facts (DFT + claims); counterfactual step adds +3.3; shuffled taxonomy gives no gain |
| 27 | Transfer-tree adapters (tree learned from gradient agreement) | no gain over SFT (+0.1 / 0.0); criterion not met |

Earlier mocks (2–20, `mock_eapo.py`) cover evidence-weighted rewards, knowledge-reconstruction cycles and related variants.

## Code

| Folder | Contents |
|---|---|
| `eval/` | prompts, model wrappers, zero-shot runner (`run.py`), scoring (`score.py`), test-time baselines (`tt_baselines.py`), layer probe (`probe_layers.py`, `layer_methods.py`) |
| `train/` | SFT / DPO (`sft_dpo.py`), GRPO family (`grpo.py`), knowledge-reconstruction claims (`recon_data.py`), training data (`train_data.py`), Slurm scripts |
| `analysis/` | breakdowns by area, language and taxonomy group; relatives' evidence |
| `split/` | plant-level split construction |
| `mocks/` | synthetic method screens (numpy only) |

Each script's header gives its usage. The scripts are research code run on our cluster; they read the internal item file, and an adapter for the released `data/*.jsonl` format will follow. Slurm account and partition names are placeholders.

## Licence

To be announced. Photos keep their own licences (CC0, CC BY or CC BY-SA), listed per file in `data/image_credits.csv`; credit the authors when reusing a photo.

## Citation

To be added.
