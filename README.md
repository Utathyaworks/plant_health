# AyurVQA

A multilingual visual question answering benchmark on Ayurvedic medicinal plants. Questions ask about plant identity, Ayurvedic properties (rasa, guṇa, vīrya, vipāka, doṣa effects), therapeutic use and disease reasoning, from plant photographs, in **English, Hindi, Bengali and Assamese**.

> **Not for clinical use.** This is a research benchmark. Nothing here is medical advice; do not use it for diagnosis or treatment.

## Data

| Split | Items | Questions | Plants | Notes |
|---|---|---|---|---|
| `train` | 52,305 | 13,079 | training plants | |
| `test` | 18,486 | 4,622 | 206 held-out plants | 3,256 items (814 questions) marked `hard: true` |

Each question appears in four languages (one item per language). The split is by plant: no test plant appears in any training item.

**Download.** The data (questions, 2,923 photos, photo credits) is on Hugging Face: https://huggingface.co/datasets/Utathyaworks/plant_health

```python
from huggingface_hub import snapshot_download
root = snapshot_download("Utathyaworks/plant_health", repo_type="dataset")   # data/train.jsonl, data/test.jsonl, images/, data/image_credits.csv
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

## Results

Zero-shot accuracy (%) on the full test split (18,486 items; hard: 3,256 items), photo condition. 95% bootstrap intervals over questions in brackets.

| Model | Test | Hard | English | Hindi | Bengali | Assamese |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B | **34.8** [33.8, 36.0] | 24.5 [22.3, 26.7] | **39.6** | **35.5** | **32.6** | **31.6** |
| Qwen3-VL-2B* | 31.8 [30.8, 32.8] | **25.3** [23.0, 27.7] | 35.5 | 32.7 | 28.9 | 30.1 |
| MedGemma-4B | 31.0 [30.0, 32.0] | 20.5 [18.6, 22.6] | 32.0 | 30.7 | 30.6 | 30.8 |
| InternVL3-1B | 25.5 [24.7, 26.3] | 17.5 [16.0, 19.0] | 31.3 | 27.5 | 21.1 | 22.1 |
| SmolVLM2-2.2B* | 21.9 [21.2, 22.6] | 18.0 [16.5, 19.7] | 25.3 | 26.2 | 17.0 | 19.1 |

\* Replies without an option letter scored by the highest first-token option probability.

**Test-time methods and post-training** (Qwen2.5-VL-3B, the 4,620 property-direction items of the test set; 95% bootstrap intervals by question)

| Method | Accuracy |
|---|---|
| Zero-shot | 37.2 [35.1, 39.3] |
| Chain-of-thought | 32.4 [30.4, 34.4] |
| Self-consistency (8 samples) | 35.3 [33.4, 37.2] |
| Translate to English | 32.0 [30.1, 34.0] |
| Plain LoRA SFT | 43.1 [40.5, 45.4] |
| SFT with relatives' soft targets | 43.2 [40.7, 45.5] |
| GRPO, DAPO, DPO, knowledge-reconstruction SFT → GRPO | running |

**Internal layers** (Qwen2.5-VL-3B, all 18,486 test items). Correct answers settle earlier (median layer 31 of 36) than wrong ones (34).

| Readout | Accuracy |
|---|---|
| Final layer | 34.7 |
| DoLa | 28.3 |
| VCD | 34.7 |
| Layer trajectory | 34.6 |
| Learned layer ensemble | 33.0 |
| Consensus over the four language versions | 35.6 |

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

Data, knowledge base and knowledge graph (on Hugging Face): [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial research only. Source content keeps its own licence or terms ([SOURCES.md](SOURCES.md)). Photos keep their own licences (CC0, CC BY or CC BY-SA), listed in `data/image_credits.csv`. Code: to be announced.

## Citation

To be added.
