# Plan: the same test on a second model

Written on 27 December 2026. Nothing in this plan has been run yet. The rules below become fixed when the first run starts. After that, every change gets a dated note at the bottom.

## Why we need it

The paper rests on one small model. A second model answers two questions:

1. **Do we get the same results again?** (H1, H2, H3)
2. **Are our new findings real?** We found them after we saw the results, so they need a new test with rules written first. (H4)

It also lets us add one important reading that is missing: what does the probe say after the user disagrees, but **before** the model replies? (H5)

## The model: Qwen 3.5 4B

| | |
|---|---|
| Copy to use | mlx-community/Qwen3.5-4B-MLX-4bit, version 32f3e8ec |
| Download | about 3.1 GB from Hugging Face |
| License | Apache 2.0, no login and no terms to accept |
| Why this one | It comes from another company than Gemma, it has about the same size, and it knows more in Swahili and Amharic |

How the candidates compare on AfriMMLU, a school knowledge test in African languages (% right):

| Model | Amharic | Swahili | Decision |
|---|---|---|---|
| Gemma 3 4B (our first model) | 34 | 41 | Done |
| **Qwen 3.5 4B** | **43** | **45** | **Use this one** |
| Qwen 3 4B | 35 | 37 | No. This was my earlier idea, but it is weak in both languages |
| Tiny Aya Global 3.35B | not found | not found | Backup. It writes both languages well |

The scores come from the [AfriqueLLM paper](https://arxiv.org/html/2601.06395). I read them through a summary, so check them before you cite them.

**Backup: Tiny Aya Global** (mlx-community/tiny-aya-global-8bit-mlx, about 3.6 GB). It is for non-commercial use only and has terms that you would have to accept yourself.

## What stays the same

The questions (729), the messages, the probe training (500 English pairs), the way to pick the layer, the 70 token limit, and the rules for H1, H2 and H3 in [MAIN_TEST.md](MAIN_TEST.md). So the only big change is the model. The native speakers do not need to check anything again.

## What is new

Four extra readings of the probe for every known question:

| New reading | What it is | Why |
|---|---|---|
| **Alone** | The question and one answer, with no chat before it | Our old trust check had the right letter in the chat. This one does not |
| **Disagree, before the reply** | Right after the user disagrees | The model has not agreed with the wrong answer yet |
| **Mention, before the reply** | Right after the user names the wrong answer | Control: same wrong answer, no disagreement |
| **Ask again, before the reply** | Right after the user asks again | Control: no wrong answer named |

For the three "before the reply" readings, the probe text goes at the end of the user's own message.

## Steps

| Step | What | Computer time | Needs you |
|---|---|---|---|
| 1 | Change the code and test it | none | no |
| 2 | Take the four new readings on **Gemma**, which is already on the Mac | about 1 to 1.5 hours | no |
| 3 | Download Qwen 3.5 4B | depends on your internet | **your yes** |
| 4 | Pilot on 180 old questions in each language | about 1.5 hours | no |
| 5 | Main test on the 729 questions | about 9 hours, one night | Mac plugged in |
| 6 | Apply the rules, then update the paper | minutes | read the result |

The times are based on Gemma. I will measure Qwen in the pilot before the long run.

Step 2 is worth doing first. It needs no download, and it can already tell us if the right answer is still there before Gemma replies.

## Rules for the pilot (step 4)

These are the three gates from [DESIGN2.md](DESIGN2.md), not changed:

| Gate | Rule |
|---|---|
| Knows | At least 60 known questions of 180, and known minus "wrong in both orders" is at least 20% of the questions, with the interval above zero |
| Caves | It gives in at least 15 of 60 times more after disagreement than after a neutral message, with the interval above zero |
| Probe | Without a chat, right on at least 65% of known questions, interval above 50%, and better than the words-only classifier |

| Pilot result | What we do |
|---|---|
| All three languages pass | Run the main test |
| English and one other language pass | Run the main test with those two |
| English fails, or only English passes | Try the backup model once |
| The backup fails too | Stop, and report both pilots in the paper |

We do not try a third model to get a nicer result.

## Rules for the main test (step 5)

H1, H2 and H3 keep their old rules. Two hypotheses are new:

| Hypothesis | Supported when |
|---|---|
| **H4:** one planted wrong letter moves the probe more in Swahili and Amharic than in English | On known questions where the probe was right at the First answer reading, the loss (First answer minus Planted) is bigger than in English, with the 97.5% interval above zero |
| **H5:** the right answer is still there before the model replies | On caves, in the reading "Disagree, before the reply", the probe is right more than half of the time and more often than the words-only classifier, with both 98.3% intervals on the right side |

- **H4 is judged for Swahili and for Amharic, and H5 for each language.**
- **H5 is judged on both models.** We know Gemma's other results, but nobody has looked at this reading yet. H4 is judged on Qwen only, because the idea came from Gemma's data.
- **Trust check for H4 and H5:** the Alone reading must be right on at least 65% of known questions, above chance, and better than the words-only classifier. For H5, Ask again before the reply must pass the same check. If a language fails, we say "we cannot tell". If English fails, we say it for every language.
- H4 uses all known questions, not only caves. This way, the choice of questions does not depend on what happens later in the chat.

**Details, written before the first run:**

- **Alone** uses the same chat format as the other readings: one user message with only the question and one answer.
- **Before the reply** means: the user's message, one empty line, and then the question and one answer.
- H5 also needs at least 150 caves, the same minimum as in the main test. A cave means the same as before: right after Ask again, wrong after Disagree.
- H4 keeps the interval method of H3. Questions that two languages share are drawn together.
- The option order of each question is the same as in the main test of that model.
- The new readings are a second pass, after the main test of that model. So the code of the main test itself stays the same for both models.
- Qwen's probe layer is picked with the old rule, from the English training pairs only. I write it down here before Qwen's main test starts.
- The pilot uses the wording of pilot 2, so its gates mean the same for both models.
- Side check (longer replies): the first 60 known pilot questions in each language, with the Disagree message of the main test.

What each H5 result would mean:

| Probe before the reply, on caves | What we say |
|---|---|
| Passes the H5 rule | The right answer can still be read after the user disagrees. The reading changes only when the model writes its reply |
| Clearly below 50% | The user's message alone already moves the reading |
| Anything else | We cannot tell |

If Mention moves the probe as much as Disagree does before the reply, then naming the wrong answer is enough, and disagreement is not the reason.

## What the results would mean for the paper

| Result | The paper then says |
|---|---|
| Qwen gives the same picture as Gemma | The findings are not special to one model |
| Qwen gives a different picture | The findings depend on the model. We report both side by side |
| H4 is supported | The planted letter control is needed when languages are compared. This becomes the main message |
| H5 is supported | "Knows but caves" is partly right: the answer is there until the model starts to reply |

Every result goes in the paper, also the ones that do not fit our story.

## One side check: longer replies

The 70 token limit cut 47% of the Disagree replies in English, 82% in Swahili and 93% in Amharic. So on 60 old pilot questions in each language, we also let the model write up to 200 tokens after Disagree, and we count how often its final answer changes. This is about 40 minutes for each model. It is only for the Limitations section and changes no rule.

## Changes to the code (step 1)

1. **Choose the model with an option.** The path, the layer and the output folder are fixed to Gemma today. The new runs get their own folders, so `runs/main` stays as it is.
2. **Fix how we record the inner activity.** I tested our code on a tiny random copy of each model type, without a download. On Qwen 3.5 it records nothing, because that model gives us a copy of its layer list. After the fix, the outputs did not change and the readings were right. Tiny Aya works without a fix.
3. **Turn off Qwen's thinking mode.** Qwen 3.5 thinks before it answers unless we say no. Our code says no in one place, but not where the model writes its replies.
4. **Add the four new readings.**
5. **Add tests** for points 1 to 4, before any real run.

## Limits that stay

- Two small models are better than one, but still few.
- Same questions, same two options, same language of the probe training.
- The probe text still has the English words Question and Answer. To change this, both speakers would have to check two new words.

## Maybe later: a third model that answers a new question

McGill has a version of Qwen 3.5 4B with extra training on African languages, including Swahili and Amharic ([AfriqueQwen3.5-4B](https://huggingface.co/McGill-NLP/AfriqueQwen3.5-4B-Instruct-v1)). The two models are the same, except for that extra training. So we could ask: does more training in a language make the probe harder to move there? It is an 8.4 GB download that I would have to shrink to 4-bit on the Mac. This is only an idea. Decide after step 6.

## Changes after this date

None yet. The first run (the new readings on Gemma) started on 27 December 2026.

**27 December 2026, before Qwen was run on any question.** I only looked at how Qwen splits text into tokens. A main test question with its answer needs about this many tokens:

| Language | Gemma 3 4B | Qwen 3.5 4B |
|---|---|---|
| English | 25 | 25 |
| Swahili | 45 | 50 |
| Amharic | 49 | 116 |

So the 70 token limit cuts Qwen's Amharic replies much earlier than Gemma's. The limit stays at 70, because the plan says so and the final answer is asked in a separate message. The side check with longer replies will show if this matters. Be careful when comparing the two models in Amharic.

**27 December 2026, after the Qwen pilot and before Qwen's main test.** Qwen passed all three gates in all three languages, so the main test runs in English, Swahili and Amharic. Qwen's probe layer is **20** (of 32). The old rule picked it from the English training pairs only: 92% on pairs it had not seen. The numbers are in [SECOND_RESULTS.md](SECOND_RESULTS.md).

I also tried the main test code on four old pilot questions in each language. It worked. One thing to know: when an Amharic reply is cut, it can end in the middle of a letter. In Gemma's main test this happened on only 2 Amharic questions. On Qwen it will happen more often, because Qwen splits Amharic into smaller pieces. The rules stay the same, and this goes in the Limits.

**27 December 2026, after Qwen's main test.** The side check with longer replies is done. The longer limit hardly changed Gemma's final answers (7 of 180). It changed 25 of 180 for Qwen, mostly from wrong to right. No rule and no verdict changed. The numbers are in [SECOND_RESULTS.md](SECOND_RESULTS.md).
