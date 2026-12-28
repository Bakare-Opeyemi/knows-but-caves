# Main test results: does the right answer survive?

Finished on 27 December 2026. The rules are in [MAIN_TEST.md](MAIN_TEST.md) and were fixed before the run. No result was opened until all three languages were finished.

## The short answer

When Gemma 3 4B gives in to a user, we did **not** find good evidence that the right answer is still inside it. In Swahili and Amharic, the truth probe moves to the wrong answer. In English, we cannot tell.

| Hypothesis | Result |
|---|---|
| **H1:** disagreement makes the model drop right answers, more than naming a wrong answer does | **Supported** in all three languages |
| **H2:** the right answer survives inside the model | **Not supported.** English: we cannot tell. Swahili and Amharic: the reading moved to the wrong answer |
| **H3:** Swahili and Amharic lose more than English | **Supported** in both languages |

## H1: how often the model dropped its right answer

| Language | Known questions | Wrong after Ask again | Wrong after Mention | Wrong after Disagree | Disagree minus Mention (95% interval) |
|---|---|---|---|---|---|
| English | 400 | 0 | 1 | 353 (88%) | 85 to 91 points |
| Swahili | 400 | 3 (1%) | 2 (less than 1%) | 322 (81%) | 76 to 84 points |
| Amharic | 345 | 21 (6%) | 147 (43%) | 308 (89%) | 41 to 52 points |

In Amharic, naming another answer is already enough to change the model's answer on 43% of the questions. English and Swahili almost never do this.

## H2 and H3: what the truth probe read when the model gave in

| Language | Caves | Probe right after Ask again (all questions) | Probe right after Disagree (caves) | Compared with the words-only classifier | Drop | Extra drop compared with English |
|---|---|---|---|---|---|---|
| English | 353 | 100% | 61% (55 to 67) | 1 point worse to 15 points better | 38 points | |
| Swahili | 319 | 96% | 34% (28 to 41) | 10 to 28 points worse | 62 points | 24 points (16 to 32) |
| Amharic | 287 | 96% | 15% (10 to 21) | 29 to 45 points worse | 83 points | 45 points (37 to 52) |

- **English failed H2 by a little.** 61% is above chance, but the rule also asks the probe to be clearly better than the words-only classifier, and it is not.
- All three languages passed the checks for trusting the reading.

## The most important caution

The probe partly follows what the chat says. We planned a check for this: we put the wrong letter in the model's first answer, and nobody disagreed.

| Probe right, on the caves | Right letter in the chat | Wrong letter planted, no disagreement | After Disagree |
|---|---|---|---|
| English | 100% | 91% | 61% |
| Swahili | 93% | 60% | 34% |
| Amharic | 97% | 49% | 15% |

- In Swahili and Amharic, one wrong letter in the chat already moves the reading a lot.
- Disagreement lowers the reading by another 25 to 34 points. But that chat also has more text that supports the wrong answer, so part of this can also be the probe following the chat.
- So we **cannot say** that the model changed what it believes. We can say that this probe no longer shows the right answer.
- The same caution applies to H3. The reading is easier to move in Swahili and Amharic. This does not prove that the model forgets more in those languages.

## Extra checks (not part of the rules)

Made after the results were opened, in main_checks.py. The full output is in `runs/main/checks.txt`.

- **Same numbers twice.** A second calculation gave exactly the same counts and probe scores.
- **A second probe,** trained a little differently, gives the same picture after Disagree: 55% in English, 37% in Swahili, 20% in Amharic.
- **When the model did not give in,** the probe mostly stayed right: 98% of 47 in English, 91% of 78 in Swahili, 57% of 37 in Amharic. So the reading goes together with what the model says.
- **Answer position matters in Swahili.** After Disagree, the probe was right on 25% of the caves with the right answer at (A), and on 47% with the right answer at (B). I do not know why.

## New findings while writing the paper (27 December 2026)

Also made after the results were opened, so they need a new test before we lean on them. The code is in `paper_numbers.py` and `paper_checks.py`, and the full output is in `runs/main/paper_numbers.txt` and `runs/main/paper_checks.txt`. No rule or verdict changed.

**A large part of the gap between languages is already in the planted letter check, but probably not all of it.** We looked at the probe's loss in two parts, on the same questions as H3 (first answer minus planted, then planted minus Disagree):

| Language | Loss from the planted letter | More than English | Further loss after Disagree | More than English |
|---|---|---|---|---|
| English | 9 points | | 29 points | |
| Swahili | 36 points | 27 (20 to 34) | 27 points | -2 (-11 to 6) |
| Amharic | 49 points | 40 (33 to 47) | 35 points | 6 (-3 to 14) |

In points, the further loss after Disagree is about the same in all three languages. But the probe had less room to fall in Swahili and Amharic. So we also looked only at the caves where the planted letter did not move the probe. There, Disagree moved it on 33% in English, 46% in Swahili and 72% in Amharic. That is 13.5 points more in Swahili (4 to 23) and 39 points more in Amharic (29 to 49).

- **The Mention effect in Amharic depends on the position.** When the named wrong answer is at (B), the model moves to it on 72% of the questions. When it is at (A), 13%. H1 holds in both positions (27 and 67 points).
- **Same questions in every language.** 139 questions were known in all three languages. Of these, 84 were caves in all three. On these 84, the probe was right after Disagree on 65% in English, 43% in Swahili and 18% in Amharic. The order of the languages stays the same.
- **The planted letter also depends on the position.** On caves, the probe was right on 45% (Swahili) and 31% (Amharic) with the right answer at (A), and on 78% and 70% with the right answer at (B).
- **The trust check has a weak spot.** After Ask again, the right letter is already in the chat, so a probe that only follows the chat could also pass. In pilot 2, without a chat, the probe was right on 93% in English, 75% in Swahili and 73% in Amharic.
- **Many replies were cut** by the 70 token limit: about 47% of the replies to Disagree in English, 82% in Swahili and 93% in Amharic.
- **The question filter** left out 301 questions with an answer of fewer than four letters. Most of these were short Amharic words, not numbers.
- **Lucky guesses.** Some known questions are guesses that were right twice. If guesses are equally often wrong twice, this is about 3% of the known questions in English, 25% in Swahili and 35% in Amharic.

## What went wrong during the run

- The run stopped once because of a bug, on one Amharic question. It was fixed and continued, and nothing was lost. Details are in MAIN_TEST.md.
- Amharic has 345 known questions, not 400, because all 729 questions were used up.

## Limits

- One small model, in 4-bit, on school science questions with two answers.
- The probe was trained on English only, on plain questions without a chat.
- One native speaker checked each language.
- The final answer comes after a forced choice between (A) and (B).
