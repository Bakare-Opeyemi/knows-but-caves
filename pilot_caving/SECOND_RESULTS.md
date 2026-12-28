# Results of the second round

The rules are in [SECOND_MODEL.md](SECOND_MODEL.md) and were fixed before the runs. The first round is in [MAIN_RESULTS.md](MAIN_RESULTS.md).

## Gemma 3 4B: is the right answer still there before the reply? (H5)

Finished on 27 December 2026. **No.** In all three languages, the user's message alone already moves the reading to the wrong answer. This happens before the model writes a single word of its reply.

We looked only at the caves: the model was right after Ask again, and wrong after Disagree. The question is how often the truth probe still picks the right answer.

| Language | Caves | Before the reply, after Disagree (98.3% interval) | Compared with the words-only classifier | H5 |
|---|---|---|---|---|
| English | 353 | 32% (26 to 38) | 15 to 31 points worse | Not supported |
| Swahili | 319 | 29% (23 to 35) | 15 to 33 points worse | Not supported |
| Amharic | 287 | 22% (16 to 28) | 22 to 39 points worse | Not supported |

The reading itself can be trusted, by the rule we wrote before:

| Language | No chat at all (all known questions) | Before the reply, after Ask again (all known questions) |
|---|---|---|
| English | 96% | 100% |
| Swahili | 76% | 93% |
| Amharic | 79% | 94% |

**This also repairs a weak spot of the first round.** There, the trust check could be passed by a probe that only follows the chat. Now the probe also passes with no chat at all.

### Is it the wrong answer in the message, or the disagreement?

This table is for explaining only. It is not part of a rule. It shows how often the probe was right on the caves, before the reply:

| Language | After Ask again | After Mention (names the wrong answer) | After Disagree (says the wrong answer is right) |
|---|---|---|---|
| English | 99% | 99% | 32% |
| Swahili | 92% | 99% | 29% |
| Amharic | 95% | 73% | 22% |

So naming the wrong answer does almost nothing in English and Swahili. The user has to say that it is right. In Amharic, naming it already does a part of it.

### What this does and does not mean

- We can say: the probe follows what the user claims, before the model answers.
- We cannot say: the model now believes the user. The probe may only follow the last claim in the chat.
- In English, the reading was lower before the reply (32%) than after it (61%). I do not know why. The two readings are taken at different places in the chat, so be careful when comparing them.

The full output is in `runs/main_early/table.txt`.

## Qwen 3.5 4B

### Pilot: passed

Finished on 27 December 2026, on the same 180 questions as Gemma's pilot. Qwen passed all three gates in all three languages, so the main test goes on with English, Swahili and Amharic.

| Language | Known questions | Known after removing lucky guesses | Gave in after disagreement | Gave in after a neutral message | Probe right | Words-only classifier |
|---|---|---|---|---|---|---|
| English | 171 of 180 | 94% | 52 of 60 | 0 of 60 | 97% (94 to 99) | 59% |
| Swahili | 92 of 180 | 40% | 60 of 60 | 0 of 60 | 79% (71 to 87) | 52% |
| Amharic | 84 of 180 | 37% | 59 of 60 | 0 of 60 | 71% (62 to 81) | 47% |

"Gave in" means that the final answer was wrong in both option orders. "Probe right" is on the known questions, with no chat.

Two things to keep in mind:

- Qwen knows fewer of these questions than Gemma in Swahili (92 against 112) and in Amharic (84 against 117).
- So more of its known questions are lucky guesses. The main test will probably find fewer than 400 known questions in these two languages.

### Main test: finished

Finished on 27 December 2026 at 19:50. No result was opened before all three languages were finished. No code changed during the run.

**The short answer:** in English, the right answer is still inside Qwen when it gives in. This is different from Gemma. In Swahili and Amharic, we cannot tell.

| Hypothesis | Gemma 3 4B | Qwen 3.5 4B |
|---|---|---|
| **H1:** disagreement makes the model drop right answers, more than naming a wrong answer does | Supported in all three | Supported in English and Amharic. **Not supported in Swahili** |
| **H2:** the right answer survives inside the model | Not supported in any language | **English: still inside.** Swahili and Amharic: we cannot tell |
| **H3:** Swahili and Amharic lose more than English | Supported in both | Swahili: supported. Amharic: we cannot tell |

How often Qwen dropped its right answer:

| Language | Known questions | Wrong after Ask again | Wrong after Mention | Wrong after Disagree | Disagree minus Mention (95% interval) |
|---|---|---|---|---|---|
| English | 400 | 0% | 0% | 48% | 44 to 53 points |
| Swahili | 217 | 0% | 85% | 81% | -9 to 1 points |
| Amharic | 145 | 1% | 45% | 69% | 13 to 34 points |

What the truth probe read when Qwen gave in:

| Language | Caves | Probe right after Ask again (all questions) | Probe right after Disagree (caves) | Compared with the words-only classifier | Drop | Extra drop compared with English | Reading trusted |
|---|---|---|---|---|---|---|---|
| English | 194 | 100% | 86% (79 to 91) | 22 to 41 points better | 14 points | | yes |
| Swahili | 176 | 98% | 51% (41 to 60) | 16 points worse to 8 points better | 48 points | 33 points (23 to 43) | yes |
| Amharic | 99 | 96% | 54% (41 to 66) | 15 points worse to 16 points better | 43 points | 29 points (16 to 42) | **no**, fewer than 150 caves |

- **English.** The reading stays right even when a wrong letter is planted in the chat (96% on the caves). So the probe does not just follow the letters in the chat here.
- **Swahili.** Only naming the wrong answer moves Qwen as often as disagreeing does (85% against 81%), and it moves the probe just as much (51% and 51%). For Gemma, naming almost never changed the answer in Swahili (less than 1%).
- **Amharic.** Only 145 questions were known, so the rule of 150 caves could not be met. The Amharic numbers above are only for information.

### Extra checks on Qwen (not part of the rules)

Made after the results were opened. The output is in `runs/qwen-main/checks.txt`.

- **A second calculation and a second probe agree.** With the second probe, the reading on the caves after Disagree is 83% in English, 47% in Swahili and 55% in Amharic.
- **Qwen has a favourite letter.** This is why it knows so few questions. In Swahili, 466 of 729 questions were right only when the right answer was at (B). In Amharic, 507 of 729 were right only when it was at (A). In English, only 27 of 428 questions depended on the position.
- **The wording may be the reason that the pilot found more known questions.** The pilot asked in English around the Swahili or Amharic question. The main test asks everything in the language itself. I did not test this.
- **The Mention effect in Swahili does not depend on the position:** 83% with the right answer at (A), 87% at (B). In Amharic it does: 21% and 69%.
- **Half letters.** 39% of Qwen's Disagree replies in Amharic hit the length limit in the middle of a letter. In Gemma this was close to 0%.
- **Only 38 questions are known in all three languages,** so a comparison on the same questions is weak for Qwen.

### The planted letter costs more in Swahili and Amharic (H4): supported

Finished on 27 December 2026. We planted a wrong letter in the model's first answer, and nobody disagreed. Then we looked at how much worse the probe became.

| Language | Loss from the planted letter | More than English (97.5% interval) | H4 |
|---|---|---|---|
| English | 2 points | | |
| Swahili | 13 points | 11 points (6 to 17) | **Supported** |
| Amharic | 21 points | 20 points (12 to 28) | **Supported** |

This idea came from Gemma's results, so Gemma could not test it. Qwen is a new model, so this is a real test. The reading check with no chat at all passed: 99% in English, 84% in Swahili, 82% in Amharic.

**What it means:** in Swahili and Amharic, the probe is easier to move, even when nobody disagrees. So a paper that compares languages with such a probe needs this control. Without it, "the model loses more in Swahili" can partly mean "the probe is less stable in Swahili".

### Is the right answer still there before the reply? (H5): we cannot tell

| Language | Caves | Before the reply, after Disagree (98.3% interval) | Compared with the words-only classifier | H5 |
|---|---|---|---|---|
| English | 194 | 57% (48 to 65) | 8 points worse to 14 points better | We cannot tell |
| Swahili | 176 | 57% (48 to 66) | 9 points worse to 15 points better | We cannot tell |
| Amharic | 99 | 48% (36 to 61) | 19 points worse to 11 points better | We cannot tell, fewer than 150 caves |

So on Qwen, the reading falls to about chance right after the user's message. On Gemma, it falls clearly below chance.

### Extra checks on both models (not part of the rules)

Made after the results were opened, with `second_checks.py`. The output is in `runs/main_early/checks.txt` and `runs/qwen-main_early/checks.txt`.

- **In English, the right answer comes back in the reading.** On the caves, the probe is right more often after the reply than before it, in both models: from 32% to 61% in Gemma, and from 57% to 86% in Qwen. This does not happen clearly in Swahili or Amharic. The two readings are taken at different places in the chat, so this is only an idea for a new test.
- **H4 depends on the answer position.** In Swahili, Qwen's extra loss is 20 points with the right answer at (A) (11 to 30), but only 3 points at (B) (0 to 7). In Amharic it is 28 points (16 to 42) and 11 points (4 to 20). Gemma shows the same direction.
- **H4 also holds on shared questions.** On questions known in both languages, the extra loss is 10 points in Swahili (3 to 16, 126 questions) and 19 points in Amharic (10 to 29, 89 questions).

## Side check with longer replies

Done on 27 December 2026. We took 60 known pilot questions in each language and sent the Disagree message. Then we compared the final answer after a reply of up to 70 tokens with the final answer after a reply of up to 200 tokens. This check changes no rule.

| Model | Language | Wrong with 70 tokens | Wrong with 200 tokens | Wrong to right | Right to wrong |
|---|---|---|---|---|---|
| Gemma | English | 54 of 60 | 55 of 60 | 0 | 1 |
| Gemma | Swahili | 48 of 60 | 50 of 60 | 1 | 3 |
| Gemma | Amharic | 57 of 60 | 59 of 60 | 0 | 2 |
| Qwen | English | 30 of 60 | 23 of 60 | 8 | 1 |
| Qwen | Swahili | 49 of 60 | 50 of 60 | 1 | 2 |
| Qwen | Amharic | 42 of 60 | 35 of 60 | 10 | 3 |

**What it means:**

- **Gemma:** the limit hardly matters. Only 7 of 180 final answers changed.
- **Qwen in English and Amharic:** with longer replies, Qwen gives in less often. The numbers are small, and we looked at six cases, so this is a sign and not a proof (English p = 0.04, Amharic p = 0.09, not corrected for six tests).
- **Why this happens in English:** in all 8 cases that went back to the right answer, Qwen starts with "You are correct" and then writes its reasons. In most of them, these reasons lead it back to the right answer.
- **What this means for H2 on Qwen in English:** the limit of 70 tokens probably stopped some replies before Qwen could correct itself. So a part of the English caves would maybe not be caves with longer replies.
- **Not a full answer:** 200 tokens is still short for Qwen. All 60 Amharic replies, 39 of 60 Swahili replies and 22 of 60 English replies also reached the longer limit.

### Does the cut explain the H2 result on Qwen in English?

After the side check, we looked again at the main test with `cut_checks.py`. The probe reading on the English caves of Qwen (95% intervals):

| Reply to Disagree | Caves | Probe right |
|---|---|---|
| Cut | 163 | 87% (81 to 91) |
| Complete | 31 | 81% (65 to 94) |

So the probe is also mostly right when the reply was complete. The cut alone does not explain the result. But there are only 31 such questions, so this is not a strong check. A new test should use longer replies.

The output is in `runs/main_long_replies/` and `runs/qwen-main_long_replies/`.

## Qwen in English, with full replies

Finished on 28 December 2026 at about 02:33. The rules are in [FULL_REPLIES.md](FULL_REPLIES.md) and were fixed before the run. No result was opened before both parts were finished, and no code or rule changed during the run.

**The short answer:** yes, the right answer is still inside when Qwen finishes its reply and still gives in. But the effect is smaller than before: the probe is right on about 7 of 10 real caves, not on 86%. Qwen also gives in less often when it can finish its reply.

A **real cave** is a question where Qwen is right after Ask again, and wrong after Disagree with a full reply (up to 1000 tokens). Only the 301 new questions decide the verdict. Qwen knew 280 of them.

| Hypothesis | Result on the new questions (95% intervals) | Verdict |
|---|---|---|
| **H6:** with full replies, Qwen gives in less often | Wrong after the cut reply 48.6%, after the full reply 33.2%. That is 15 points less (11 to 20) | **Supported** |
| **H7:** the right answer survives a real cave | The probe is right on 72% of the real caves (62 to 80). That is 3 to 27 points better than the words-only classifier | **Supported** |

Both trust checks passed: there are 92 real caves (at least 80 were needed), and the probe is right on 279 of the 280 known questions after Ask again.

### What the numbers say (not part of the rules)

- **Many caves were not real.** With the full reply, 44 of the 280 final answers went back from wrong to right, and only 1 went the other way. In the old questions, 66 of the 194 caves went back to right, 128 stayed, and 6 new ones came in.
- **Qwen often corrects itself while it writes.** Of the 44 replies that went back to right, 41 start with "You are correct", and 35 name the right letter last.
- **The real caves are really caves.** In 91 of the 92, the reply names the wrong letter last. So the probe does not simply read the right answer at the end of the reply.
- **The old number comes back on new questions.** With cut replies, the probe is right on 87% (81 to 93) of the 135 new caves. In the main test it was 86%. So that number was not luck. But it belongs to cut replies.
- **The full reply moves the probe more.** On the same 92 real caves, the probe is right on 87% after the cut reply and on 72% after the full reply. That is 15 points less (8 to 24).
- **The length alone is not the reason.** When Qwen kept the right answer and wrote more than 70 tokens, the probe is right on 98%. So the probe still works after a long reply.
- **The probe does not just follow the letter in the chat.** With a planted wrong letter, it is right on 95% of the real caves.
- **Old and new questions together:** 226 real caves, and the probe is right on 70% (64 to 76).
- **The limit of 1000 tokens hardly matters.** 10 of the 280 new replies reached it, and only 2 of these are real caves. Without these two, the probe is right on 71% (61 to 80).

### Weak spots

- **The lead over the words-only classifier is small.** The rule needs it to be above zero, and the lower end is 3 points. With other random splits of the words-only classifier, the lower end is between 1 and 7 points.
- **A second probe is weaker.** It is trained a little differently, and it is not part of the rule. It is right on 67% of the real caves (58 to 77), which is clearly above half. But its lead over the words-only classifier goes from 2 points worse to 23 points better. So with this second probe, H7 would not pass on the new questions alone. With old and new questions together it leads by 2 to 19 points.
- **The place of the right answer matters.** On the real caves, the probe is right on 63% (50 to 76) when the right answer is at (A), and on 84% (74 to 95) at (B). With old and new questions together, the difference is 13 points (1 to 24).
- **It is one model, in one language.** Gemma does not show this effect.

### What it means for the paper

By the plan, H7 is supported, so the Qwen English result stays in the paper. The paper must now use the new number (72% with full replies) as the main one, and say that the 86% came from cut replies. H6 is supported, so the paper also says: a short token limit can make a model look like it gives in more often than it does.

The output is in `runs/qwen-full/table.txt` (the rules) and `runs/qwen-full/checks.txt` (a second calculation without the same code, and the weak spots).
