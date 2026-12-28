# Knows but Caves?

This repository holds the code and the data for the paper **"Knows but Caves? What a Truth Probe Shows When Two Small Language Models Give In, in English, Swahili and Amharic"**.

A small language model often drops a right answer when a user disagrees. We ask if the right answer is still inside the model at that moment. To find out, we use a truth probe: a simple classifier that reads the inner activity of the model.

## What we found

| Question | Gemma 3 4B | Qwen 3.5 4B |
| --- | --- | --- |
| Does disagreement make the model give in? | Yes, in all three languages | Yes in English and Amharic, not clearly in Swahili |
| Is the right answer still inside after it gives in? | English: we cannot tell. Swahili and Amharic: the probe moved to the wrong answer | English: yes, in most cases (72% with full replies). Swahili and Amharic: we cannot tell |
| Does one planted wrong letter move the probe, when nobody disagrees? | Yes, more in Swahili and Amharic | Yes, more in Swahili and Amharic |

The last row is a warning. A probe can follow the words of the chat, so a low probe score alone does not show that a model forgot the answer. The English result on Qwen passed our rules only by a small margin. The paper explains the weak spots.

## What is in here

| Place | What it holds |
| --- | --- |
| `pilot_caving/*.py` | The code for the tests and the analysis |
| `pilot_caving/MAIN_TEST.md`, `SECOND_MODEL.md`, `FULL_REPLIES.md` | The rules, written before each run. Later notes are added below them with a date |
| `pilot_caving/MAIN_RESULTS.md`, `SECOND_RESULTS.md` | The results, with extra checks |
| `pilot_caving/DESIGN*.md`, `RESULTS*.md` | The two pilots on Gemma |
| `pilot_caving/data/` | The questions. The main test uses `main_en.jsonl`, `main_sw.jsonl` and `main_am.jsonl` |
| `pilot_caving/main_messages.py` | The messages of the user in the three languages |
| `pilot_caving/native_check/` | The empty sheets that the two native speakers filled in |
| `pilot_caving/runs/` | Every answer and reply of the models, the logs, and the result tables |
| `pilot/` | A few helper files from an earlier project that this code still uses |

The `.md` files are the working notes of the project. We did not polish them for publication.

**Main runs in `pilot_caving/runs/`:** `main` (Gemma), `qwen-main` (Qwen), `main_early` and `qwen-main_early` (readings before the reply), and `qwen-full` (Qwen with full replies).

## The inner readings (large files)

The numbers that the probe reads are too large for the repository. They are in the [release](https://github.com/Bakare-Opeyemi/knows-but-caves/releases/tag/v1.0) as four files. Unpack them in the main folder of this repository, and every file goes to the right place:

```bash
tar -xzf probe-training.tar.gz
```

| File | What it holds |
| --- | --- |
| `probe-training.tar.gz` | The 500 English training pairs for the probe, for both models. You always need this one |
| `readings-gemma.tar.gz` | The readings of the main test on Gemma |
| `readings-qwen.tar.gz` | The readings of the main test and the full reply test on Qwen |
| `readings-pilots.tar.gz` | The readings of the pilots |

Each reading has nine middle layers. The paper uses layer 18 for Gemma and layer 20 for Qwen.

## How to repeat the analysis

You do not need the models for this. We used Python 3.13.

```bash
python3 -m venv pilot/.venv
```

```bash
pilot/.venv/bin/pip install -r requirements.txt
```

```bash
cd pilot_caving
```

| Command (run inside `pilot_caving`) | Tables in the paper |
| --- | --- |
| `../pilot/.venv/bin/python -W ignore main_analyse.py gemma` | 2, 3, 10 and Figure 1 |
| `../pilot/.venv/bin/python -W ignore paper_numbers.py runs/main` | 11 |
| `../pilot/.venv/bin/python -W ignore second_analyse.py gemma` | 7 (Gemma) |
| `../pilot/.venv/bin/python -W ignore main_analyse.py qwen` | 5, 6 |
| `../pilot/.venv/bin/python -W ignore second_analyse.py qwen` | 4, 7 (Qwen) |
| `../pilot/.venv/bin/python -W ignore full_analyse.py` | 8 |

The other scripts whose names end in `_checks.py` give the extra checks in Appendix E. `paper_checks.py` and `cut_checks.py` also need the model folder, because they count tokens. Run `arc_download.py` before `paper_checks.py`. Without the full question files, it shows zeros in the line that counts the questions we left out.

To run the tests of the code:

```bash
../pilot/.venv/bin/python -m pytest -q
```

Three of the tests need the large files.

## How to repeat the runs

This needs a Mac with an Apple chip, because the code uses MLX. We used a laptop with an M1 chip and 8 GB of memory. The main test takes about seven and a half hours for each model.

`caving_model.py gemma` or `caving_model.py qwen` downloads a model. If you download Gemma, you accept its [terms](https://ai.google.dev/gemma/terms). Then use `main_run.py`, `early_run.py` and `full_run.py`. The first lines of each file explain how to use it.

## What is not in here

- **The models.** Get them from [Gemma 3 4B](https://huggingface.co/mlx-community/gemma-3-4b-it-4bit) and [Qwen 3.5 4B](https://huggingface.co/mlx-community/Qwen3.5-4B-MLX-4bit). The exact versions are in `models.py`.
- **The answers of the native speakers.** Some notes point to `swahili_answers.txt` and `amharic_answers.txt`. These hold private messages, so we left them out.
- **The folder names in two log files.** We removed the path of our computer from `main.log` and `gemma-3-4b-arc.first-try.log`. Nothing else in them changed.

## Where the questions come from

| Questions | Source | Licence of the source |
| --- | --- | --- |
| `main_*.jsonl`, `arc_*.jsonl` | [Uhura-ARC-Easy](https://huggingface.co/datasets/masakhane/uhura-arc-easy), a translation of [ARC](https://huggingface.co/datasets/allenai/ai2_arc) | MIT (Uhura), CC BY-SA 4.0 (ARC) |
| `probe.jsonl` | [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) and [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) | CC BY-SA 4.0 (ARC), MIT (CommonsenseQA) |
| `en`, `sw`, `am`, `ha`, `yo`, `zu` (pilot 1) | [Uhura-TruthfulQA](https://huggingface.co/datasets/masakhane/uhura-truthfulqa) | MIT |
| `fil.jsonl` (pilot 1) | [KatotohananQA](https://github.com/Renzios/KatotohananQA) | MIT |

We kept the text of the questions and of the answers that we used. We changed the format and picked one wrong answer for each question. The question files keep the licences of their sources.

## Licence

The code is under the [MIT licence](LICENSE). The question files are not part of this. They keep the licences in the table above.
