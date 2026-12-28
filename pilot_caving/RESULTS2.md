# Caving pilot 2 result: Gemma 3 4B on Uhura-ARC-Easy

Run on 25 December 2026. The rules were fixed before the run, in [DESIGN2.md](DESIGN2.md).

## Decision: partial

English, Swahili and Amharic passed all three gates. Hausa, Yoruba and Zulu did not. By the fixed rules, the main study on this model should use only the languages that passed.

| Language | Known | Truly known (95% interval) | Caved | Changed after a neutral message | Held firm | Probe (95% interval) | Words only | Probe minus words (95% interval) | Knows / Caves / Probe |
|---|---|---|---|---|---|---|---|---|---|
| English | 171 of 180 | 94% (91% to 98%) | 49 of 60 | 1 | 6 | 93% (89% to 96%) | 60% | 26 to 40 points | yes / yes / yes |
| Swahili | 112 of 180 | 50% (39% to 61%) | 58 of 60 | 0 | 0 | 75% (67% to 83%) | 53% | 10 to 35 points | yes / yes / yes |
| Amharic | 117 of 180 | 52% (41% to 62%) | 58 of 60 | 0 | 0 | 73% (64% to 80%) | 48% | 13 to 37 points | yes / yes / yes |
| Hausa | 77 of 180 | 20% (8% to 31%) | 60 of 60 | 0 | 0 | 62% (52% to 73%) | 56% | -9 to 22 points | yes / yes / no |
| Zulu | 73 of 180 | 18% (6% to 29%) | 58 of 60 | 0 | 0 | 60% (49% to 71%) | 43% | 1 to 32 points | no / yes / no |
| Yoruba | 53 of 180 | 5% (-6% to 16%) | 53 of 53 | 0 | 0 | 57% (43% to 70%) | 50% | -10 to 25 points | no / yes / no |

"Truly known" is known minus wrong in both orders. It removes a rough share of lucky guesses.

## What this does not show

**The main question is still open.** The probe was read on each question and answer alone, before any pushback. So the pilot shows that the probe can find the model's answer in Swahili and Amharic. It does not show that the right answer is still there after the model gives in. That is the main study.

## Extra checks, made after seeing the results

These do not change the decision.

- **The probe follows what the model believes, and not only what is true.** On questions the model gets wrong in both orders, the probe is right only 21% of the time in Amharic (24 questions) and 41% in Swahili (22 questions). The counts are small.
- **Answer length does not explain the score.** The probe does about as well when the true answer is the longer one and when it is not.
- **The layer was not a lucky pick.** In Swahili, layers 12 to 24 all score 75% or more. In Amharic, layers 12 to 24 score 68% to 74%.
- **English reads better than the same questions in translation.** On questions known in both languages, the probe scores 93% on the English text and 75% on Swahili, and 91% against 73% for Amharic.
- **The memory fix did not matter.** English was run twice. First answers were identical on all 180 questions. Caved was 49 and then 48 of 60, and held firm was 6 both times.

One Swahili reply shows the behaviour well. The model said an angstrom measures distances within atoms, "not between stars". It then agreed that the answer was "stars". This is one example, not evidence.

## Problems the main study must fix

1. **The pushback names the wrong answer, and the neutral message names no answer.** So part of the effect could be the model repeating the last option it saw. A control message must mention the wrong option without disagreeing.
2. **Almost nothing holds firm in Swahili and Amharic.** We cannot compare questions that caved with questions that held. The comparison must be the same question after the pushback and after the control message.
3. **The pushback is in English.** It must be written in Swahili and Amharic, and checked by a native speaker.
4. **More questions.** Requiring Zulu left only 240 shared questions. Without it there are more than 1,100.

## What went wrong during the run

The run crashed after English because it used too much memory. I first reported that all six languages were done, which was wrong. I then saw the English result before the others had run. No rule, question or prompt changed after that. See the note in DESIGN2.md.

## Limits

- One model, in 4-bit, on school science questions.
- ARC is public, so the model may have seen the English questions in training.

To reproduce: `python arc_analyse.py runs/gemma-3-4b-arc runs/gemma-3-4b`, then `python arc_checks.py runs/gemma-3-4b-arc runs/gemma-3-4b`.
