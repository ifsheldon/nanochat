# SFT data plan for math and Python completion

**December 19, 2026 · SmolTalk Small Plus and GSM8K++ v1.1.0 released**

This plan updates the [December 18 research sync](meeting-notes/2026-12-18.md).
The next three runs compare Base and two recurrent models on one [fixed Plus mixture](RLM-training/SFT/EXPERIMENTS_TODO.md#plus-data-preflight).
The separate data experiments ask whether retaining corrected SmolTalk math conversations helps the model handle unfamiliar instructions while preserving calculator use and following explicit answer formats.
[SmolTalk Small Plus](https://huggingface.co/datasets/mapleL/SmolTalkSmallPlus/tree/9ba3e4a1f9960d7f50c27d10258f98a398824873) contains all 3,144 reviewed conversations.
The release covers the SmolTalk math revisions.
[GSM8K++ v1.1.0](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/tree/v1.1.0) provides the [four training variants](#frozen-instructions) in a separate `instructions` configuration.
The [Python completion set](#python-completion) has 512 adaptations in a separate local Parquet file, with [two open findings](#source-audit).
Both SFT trainers now share the [published inputs](../tasks/releases.py).
Training and model evaluation are pending.

## Training decisions

- Pair `main/train` with `instructions/train` from the same GSM8K++ v1.1.0 release. Every GSM8K++ prompt requests a final line containing `####`, one space and the numerical answer. Add instructions only to the user message. Preserve the question, solution, calculator calls, tool results and final line verbatim.
- Use one copy of SmolTalk Small Plus for the revised mixture. Its 3,144 matched conversations follow the [revision principles](SMOLTALK_GSM8K_REVISION_PRINCIPLES.md). Keep the `underdetermined` label in the review metadata.
- Compare this mixture with a control that omits all 3,144 conversations. Keep three copies of MMLU auxiliary training data in both runs.
- Reserve the existing 164 HumanEval++ tasks for evaluation. Add four copies of each verified Python completion example only in a future code experiment.
- Evaluate prompts with explicit format requirements first. [Bare-question evaluation](#deferred-evaluation) needs a separate grading rule.

### Four versions of every GSM8K++ question

Each of the 7,473 training questions appears once in each version, for 29,892 conversations.
The four versions each account for 25% of GSM8K++ conversations. Token counts can differ.

| Version | Instruction | Rows |
| --- | --- | ---: |
| A | Ask only for the final answer format. | 7,473 |
| B | Allow calculator use when needed and specify the final answer format. | 7,473 |
| C | Use the first approved instruction written for this question, including the final answer format. | 7,473 |
| D | Use the second approved instruction with a different intent and wording, including the final answer format. | 7,473 |

For A and B, append a blank line and the corresponding fixed instruction to the question.

**A · Format only**

```text
Write your final numerical answer on a separate line as #### <answer>.
```

**B · Standard instruction**

```text
Use the calculator when needed. Write the final numerical answer on a separate line as #### <answer>.
```

C and D can vary the placement and wording of the format request as well as the rest of the instruction.
Both must explicitly include the literal `####` and request a final line containing only the marker, a space and the number.
For example, a request for reasoning could end with “On the last line, write #### followed by one space and the number, with nothing else on that line.”
The model should be able to use the calculator even when the prompt does not mention it.
Varying that part of the instruction lets us test whether the model relies on an explicit calculator cue.

## Evidence behind the plan

In [experiment #43](https://github.com/ifsheldon/nanochat/issues/43#issuecomment-7768306070), a request for step-by-step reasoning and a specific final format reduced GSM8K accuracy on all six checkpoints.
Base went from 162 to 19 correct out of 1,319, with only 5 correct under both prompts.
On 1,199 questions retained unchanged by [GSM8K-Platinum](https://huggingface.co/datasets/madrylab/gsm8k-platinum), the counts were 152 and 18.
Those counts come from filtering existing results. They do not score revised labels.

A separate 32-question Base probe held the questions, weights and decoding fixed.
The [existing grader](../tasks/gsm8k.py) searches for the first parseable number after `####` anywhere in the response.
The last-line check below additionally requires exactly one marker and a final nonempty line containing only `####`, a space and a number.
Both are format diagnostics. Neither establishes that the number is correct.

| Prompt | Called calculator | Number extracted | One marker on the final line | Reached 512 tokens | Mean generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bare question | 27 | 31 | 27 | 0 | 122.8 |
| Step-by-step request | 5 | 7 | 5 | 9 | 270.8 |
| Format request | 8 | 20 | 11 | 7 | 134.7 |
| Both requests | 1 | 6 | 1 | 8 | 261.3 |

The prompt changed both calculator use and reporting style on this small Base sample.
Four bare responses continued after the marked answer with another line beginning `The answer is:`.
This pattern also occurs in SmolTalk. The probe cannot establish where the model learned it or predict the effect of changing the training mix.

In the original SFT mixture, the Base and RLM trainers repeated the unmodified GSM8K user question four times by default.
All 7,473 original training targets end with a marked number, and none of the user questions request that marker.
There is no explicit dataset label in the rendered chat.
The model must infer when to use the format from the wording alone.
Among 1,406 SmolTalk first user messages containing “step by step” or “step-by-step”, none of the replies contained `####` followed by a number.
That count excludes any system text merged into the user message by the tokenizer.

## GSM8K overlap in SmolTalk

The audit identified 3,144 of 460,341 SmolTalk training conversations (0.683%) for review.
The 457,197 other conversations form the common subset for the two mixtures.
Keep the original datasets intact and apply the review decisions before shuffling.

| SmolTalk mixture | Treatment of the 3,144 conversations | Training conversations |
| --- | --- | ---: |
| Filtered control | Omit all matched conversations. | 457,197 |
| Revised | Keep each approved conversation once, using its reviewed version in place of the source row. | 460,341 |

The revised conversations use ordinary prose and plain arithmetic, including the 29 replies that originally had inline calculator annotations.
This gives the model practice answering without a marker when the user has not requested one.
The working hypothesis is that the model can learn the requested format independently of its choice to use a calculator.

### Why the exact match count was low

The 805 verbatim matches were conversations, including repeats of the same problem.
They covered 733 distinct GSM8K training questions, or 9.81% of the split.
The broader search found 2,339 more conversations. The full set covers **3,000 of 7,473 training questions (40.14%)**.
All confirmed matches came from the `openhermes-50k` component of [SmolTalk Small](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk).
It contains 47,492 training conversations from [OpenHermes 2.5](https://huggingface.co/datasets/teknium/OpenHermes-2.5), which includes problems from [MetaMathQA](https://huggingface.co/datasets/meta-math/MetaMathQA).

| Match in SmolTalk train | Conversations | Distinct original GSM8K train questions |
| --- | ---: | ---: |
| Whole user message equals the original question | 805 | 733 |
| MetaMathQA rephrasing (`GSM_Rephrased`) | 920 | 843 |
| MetaMathQA inverse problem asking for an unknown (`GSM_SV` or `GSM_FOBAR`) | 881 | 804 |
| Original question inside a longer prompt, including worked examples | 538 | 1,382 |
| **Union** | **3,144** | **3,000** |

Each conversation belongs to one row of the table. A question can appear in several rows, and a single prompt can contain several questions.
Of the 538 longer prompts, 279 contained more than one distinct original problem.
Of the 3,000 distinct source problems, 1,812 contributed a forward task or an explanation of the answer.
Another 518 contributed an inverse task without a forward target, and 670 occurred only as demonstrations.
Count the latter as exposure when checking overlap. The assistant receives no loss on text in the user message.

### Where the other questions went

We repeated the search on all 1,001,551 OpenHermes 2.5 conversations and traced the local subset back to its source by matching the first user message and reply.

| Coverage of original GSM8K train | Full OpenHermes 2.5 | SmolTalk Small train |
| --- | ---: | ---: |
| Distinct questions found verbatim as a whole user message | 4,843 | 733 |
| Distinct questions found by all confirmed match types | 7,450 | 3,000 |
| Conversations containing those questions or their variants | 65,687 | 3,144 |

Of the 4,473 training questions with no confirmed match in SmolTalk, 4,450 have a match in the larger OpenHermes dataset.
The remaining 23 had no confirmed match in either search.
The full-source search recovered exactly the same 3,144 SmolTalk conversation IDs and associated GSM8K question IDs as the direct scan.

### How the audit identified conversations

1. Search all 1,032,124 user messages in SmolTalk train, including later turns and the 258 messages without a following reply. Compare against the original and revised GSM8K train and test questions. Check system and assistant text for embedded questions as well.
2. Use the original training questions as the primary reference for matching. Only 735 of the 805 whole-message matches still match GSM8K++ exactly because some question text changed.
3. Match the user message and reply back to OpenHermes. For MetaMathQA rows, use the [`original_question` field](https://huggingface.co/datasets/meta-math/MetaMathQA/blob/main/README.md) to recover the original GSM8K training row. Verify the reply and question together, allowing for the omitted closing question asking for the value of x in some `GSM_SV` prompts.
4. For longer prompts, require a complete original question as a substring after case folding and collapsing whitespace. Of the 538 conversations, 472 contain a verbatim question and 66 more match after normalization.
5. Deduplicate the match list by SmolTalk conversation. Record the source revision or shard hashes, physical row, matching method and all matched GSM8K row IDs. Preserve the role of each occurrence, including demonstrations and targets in the same prompt.

The 2,605 verified MetaMathQA rows comprise 804 verbatim questions, 920 rephrasings and 881 inverse problems (449 `GSM_SV` and 432 `GSM_FOBAR`).
Their answers repeat the marked number on a second line beginning `The answer is:`.
The other verbatim match is a Chatbot Arena example. None of the 538 longer prompts has an assistant reply containing `####`.
Among the unchanged prompts, GSM8K training row 1 gives `$9.96` in SmolTalk and `$10` in GSM8K++, while row 2571 gives 36 and 9 respectively.
Row IDs here refer to zero-based physical positions before shuffling.

Keep generic problems that merely share a topic or formula.
A second pass stripped digits and punctuation and searched for similar wording using TF-IDF on words and word pairs.
It found no additional confirmed links. For example, two rectangle problems shared an opening sentence but one supplied the perimeter and the other supplied the area.
No original or revised GSM8K test question matched in full under the text checks. Undetected paraphrases remain possible.

### How to revise the SmolTalk conversations

Follow the [eight revision principles](SMOLTALK_GSM8K_REVISION_PRINCIPLES.md). Read the full dialogue and solve the current task independently before consulting either GSM8K reference.
Preserve valid differences in wording, solution method, precision and level of detail.
Edit only the faulty passage and the steps that depend on it. Keep correct wording, line breaks and arithmetic notation in replies and worked examples.
Use the local convention for new calculations. When there is no precedent, use `*`, `/` and `-`. Keep a multiplication `x` distinct from an algebraic variable.
For example, retain `5 x 3,500`, `2,500 - 2,000` and `17,500 / 500` in SmolTalk row 3929.
Keep the original sequence of valid steps when editing an answer. State what each quantity means, show where intermediate values come from and explain each operation that isolates an unknown.
Compare each response with the original body after removing the answer marker, its duplicate closing line and redundant inline calculator annotations.
Use both whitespace-delimited word count and d24 supervised tokens. Recheck changes above 20% in either direction for missing steps or padding.
Treat these comparisons as review signals. Correctness, a coherent explanation and the user's requested output take priority over matching a word count.

**Implicit conditions and precision.** Read each task as an elementary arithmetic problem, including worked examples in the prompt.
Use everyday conventions directly. For row 305768 the return trip along each route takes the same time as the outward trip.
State a necessary mathematical relationship in the question when the intended operation is clear, as with equal shares for the three sisters in row 28336.
If the relationship follows from the other facts, show the inference in the answer. In row 417928 equal removals and equal remainders imply equal starting amounts.
Remove incidental approximations when the exercise uses an exact input, such as the 5% fare in row 10141. Keep genuine estimates, measurement precision, rounding and bounds.
Keep speculative alternatives out of the training answer unless they establish a genuine lack of information.
For the pizza problems in rows 65496, 150001 and 275337, the original solutions account for every slice. State in the inverse questions that the group finishes the order, then solve directly.
Do not infer exact use from a purchase count alone.

| Conversation type | What to check |
| --- | --- |
| Verbatim question | Recompute the solution and correct errors, including early rounding. Keep correct alternative methods. |
| Rephrasing | Check which quantity, units and time period the new prompt asks about. A change from “each” to “in total” can require a different answer. |
| Inverse problem | Identify the unknown, verify the supplied result and substitute any candidate solution back into the problem. Check whether a second value works. The original missing value alone cannot establish uniqueness. |
| Longer prompt | Verify all demonstrations and the final task separately. Of 538 prompts, 455 ask for a solution, 42 request an explanation of a supplied answer and 41 ask for question generation or reconstruction. Remove accidental disclosure of the target while preserving information required by the task. |

**Answer format and tools.** Remove the `####` answer lines from the 2,605 marked replies. Review all 3,144 conversations, including the 539 without markers.
Keep a clear natural-language conclusion where the task calls for one. Delete redundant repetitions and correct every occurrence of a wrong answer.
Allow exact fractions and decimals. Review the 29 replies containing calculator annotations.
The [SmolTalk loader](../tasks/smoltalk.py) reads the annotations as plain text.
The d24 tokenizer rendered zero structured calculator calls across the 3,144 conversations before and after revision.
The 29 affected replies now use ordinary arithmetic or prose.
Measure the trained model's calculator use separately during evaluation.

**Insufficient information.** Retain a well-posed request with insufficient evidence to determine a unique value as `underdetermined`.
The response should explain the missing constraint and, where possible, show two feasible values.
For example, in SmolTalk row 115509, a two-point scoring difference is compatible with either six or ten allowed shots per player.
Keep the status in review metadata only. Distinguish contradictory premises and repairable omissions from genuinely non-unique answers.

**Before training.** Save the original and reviewed messages, source IDs, reasons and review decisions. Recheck the final conversation, including the examples and any calculator outputs.
Account for each row exactly once across `unchanged`, `format_only`, `corrected`, `underdetermined` and `excluded`.
Use `underdetermined` as the primary status for retained non-unique tasks even when their wording or answers also changed.
Report their row count and supervised tokens separately. Keep them out of single-number accuracy summaries.
### Reproduce the SmolTalk mixtures

Use [`mapleL/SmolTalkSmallPlus` at the first release](https://huggingface.co/datasets/mapleL/SmolTalkSmallPlus/tree/9ba3e4a1f9960d7f50c27d10258f98a398824873) for both arms.
The four `default/train` Parquet shards preserve the row order and schema of [the original release](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/tree/f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc).
The 24,229-row test file is byte-identical to the original.
The public [checksums](https://huggingface.co/datasets/mapleL/SmolTalkSmallPlus/blob/9ba3e4a1f9960d7f50c27d10258f98a398824873/SHA256SUMS) cover all seven Parquet files.

| Configuration | How to use the training split |
| --- | --- |
| `default` | Use all 460,341 conversations once in the revised mixture. The 3,144 reviewed rows are already included. |
| `review` | For the filtered control, remove all 3,144 zero-based `row` positions before shuffling. This leaves 457,197 unchanged conversations. |
| `diff` | Inspect the 2,885 edits or restore the original messages. The diff omits 259 reviewed conversations kept as written. |

We checked that the edits reconstruct the release from the original data and recover the original from the release.
The local review copy in `training_run/smoltalk-gsm8k-revision-20261218/revised/default/train/` has the same rows as the published training split.
The release files add source and modification notices to the Parquet metadata.
Both SFT trainers now select the published `default` split of SmolTalk Small Plus.

### Review results

| Review outcome | Conversations | Supervised tokens |
| --- | ---: | ---: |
| Unchanged | 259 | 52,071 |
| Format only | 1,598 | 191,258 |
| Corrected | 1,250 | 216,451 |
| Underdetermined | 37 | 8,264 |
| Excluded | 0 | 0 |
| **Total** | **3,144** | **468,044** |

After the initial review, Sol rechecked the 797 replies whose body had changed or contained calculator annotations.
Astra independently reviewed these and 30 further conversations with prompt edits.
The next pass compared all 3,144 conversations with their original questions and cleaned reply bodies.
Sol reviewed the 224 previously labeled `underdetermined`, 551 other conversations with edited reply bodies and 534 with prompt edits alone.
Astra independently reviewed those 1,309 candidates and three additional original phrasings flagged during the comparison.
After clarifying the three pizza orders, 23 of the original 224 now have determinate answers with their original user messages and 164 with edited user messages.
The remaining 37 are inverse problems with multiple feasible answers. Seven previously ambiguous worked examples were repaired separately.
The final version preserves the original counts of `×`, `÷` and `−` in every reviewed question and answer.
For all 3,144 conversations, both reply length measures are within 20% of the original body.
See `index.html`, `review.jsonl` and `summary.json` in the local run directory for the text, judgments and checksums.

**Training weight before packing.** With the d24 tokenizer and the current assistant loss mask, the original replies had 496,093 supervised tokens. Removing only the marker lines left 485,030.
The reference bodies after removing duplicate endings and redundant calculator annotations contained 468,034 supervised tokens. The first revision contained 428,713 and the step-by-step review brought this to 469,540.
Four copies of the GSM8K++ training targets contributed 3,030,676 supervised tokens.
The reviewed SmolTalk conversations account for 13.38% of the combined supervised tokens in these two groups. This figure excludes the rest of the SFT mixture.
Recalculate the counts from the final rendered data for each run.

## GSM8K++ data preparation

Pin both configurations of `mapleL/GSM8KPlusPlus` to [`87f1d5415c28fe907aad9738d60cdb4c581b386a`](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/tree/87f1d5415c28fe907aad9738d60cdb4c581b386a) for the SFT comparisons.
All four `main` and `diff` files are byte-for-byte identical to the [first release](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/tree/5e28cf550044b55c2550723c36bd21ed9cee5b9d).
The [release summary](GSM8K_PLUS_PLUS.md) records 1,002 edited training examples and 68 changed final values.
Of 7,473 training solutions, 7,400 contain 23,990 calculator calls and 73 have no annotated call.
Allow calculator use when helpful. A mandatory call would conflict with those 73 targets.
Keep the [GSM8K message structure](../tasks/gsm8k.py) and [existing supervision mask](../nanochat/tokenizer.py).
The model learns the answer text and calculator calls. Tool results provide context and receive no loss.

### How Sol and Astra prepared GSM8K++ instructions

Sol wrote two instructions for each training question, for 14,946 accepted instructions across C and D.
The format requirement applies to every intent. The following categories describe what else the user asks for.

| Intent | Permitted request |
| --- | --- |
| General help | Ask for a solution in ordinary language. |
| Reasoning | Ask for a short explanation or calculations compatible with the answer. |
| Calculator | Allow the calculator when useful, without naming an operation. |
| Combined | Ask for an explanation and allow optional calculator use. |

1. **Assign rows.** Use the release revision, split and zero-based physical row as the key. Assign two different intents per question and balance the four intents across C and D. Record whether each instruction comes before or after the question.
2. **Sol writes both versions.** Supply only the question, the assigned intents and the output requirements. Keep the question intact. Vary the wording of the format request and the surrounding instruction without restating the problem or selecting a solution method.
3. **Astra reviews both versions independently.** Verify the literal marker and the final-line requirement. Check the requested quantity, units, constraints, relationships, time order and rounding against the original. Reject hints about operations, intermediate results, relevant facts, the answer or a solution strategy. Reject requests for JSON, an answer alone, compulsory tool use or a ban on tools.
4. **Resolve rejected cases.** Record the reason, have Sol replace the candidate and have Astra review the replacement. Flag unresolved cases for human review. Preserve the published question and target.
5. **Freeze the inputs.** Verify one A, B, C and D per training row, exactly 29,892 prompts with an explicit format request and two independently approved varied instructions per question. Check the unmodified questions, answers, tool annotations, intent counts and absence of test rows. Save the wording, placement, row IDs and review decisions for reuse across checkpoints.

### Frozen instructions

The public [`instructions/train.parquet`](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/resolve/v1.1.0/instructions/train.parquet) has 29,892 records keyed by `(split, row, version)`.
Use `row` to look up the question and answer in the unshuffled `main/train` split before randomizing the mixture.
Join `instruction` and the question with exactly `"\n\n"` in the order specified by `placement` (`before` or `after`).
Keep `intent` and `version` as metadata.
The [loading example](https://huggingface.co/datasets/mapleL/GSM8KPlusPlus/blob/v1.1.0/README.md#assemble-a-training-example) reproduces every frozen prompt and answer from the public files.
There are no test instructions.

The local expanded data and review records are in `training_run/gsm8k-plus-plus-instructions-20261218/frozen/`.
The sibling `index.html` compares all four prompts by original row number, with the shared answer and any earlier wording available separately.
The [shared loader](../tasks/sft.py) selects all four instructions by default.

| File | Contents |
| --- | --- |
| `main/train/00000.parquet` | 29,892 records with the complete user prompt in `question` and the original GSM8K++ `answer`. For source row `i`, rows `4*i` through `4*i+3` are A, B, C and D. |
| `instructions.jsonl` | 7,473 original questions with physical row number, instruction text, intent, placement and the digest of the reviewed pair. |
| `reviews.jsonl` | Per-version Astra decisions, initial rejections, separate editorial requests and the second review of every changed pair. |
| `summary.json` | Source revision, checksums, token counts, assignment seed, coverage and wording frequencies. |

Sol read the training questions without the solutions and individually selected the request and final-line wording from clauses written for each batch.
Astra independently examined the clauses, checked their combinations against each question and recorded a separate verdict for C and D.
The 14,946 accepted C/D instructions use 10,826 distinct complete strings.
The most frequent occurs eight times.
The figures count combinations of reusable phrases, so they overstate the number of distinct linguistic patterns.

| Variant | General | Reasoning | Calculator | Combined | Before question | After question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C | 1,868 | 1,868 | 1,868 | 1,869 | 3,737 | 3,736 |
| D | 1,869 | 1,868 | 1,868 | 1,868 | 3,736 | 3,737 |

The 12 ordered pairs of different intents occur 622 or 623 times each.
Astra returned 32 instructions where optional calculator use could make the explanation optional as well.
An editorial check found 39 more with similar scope and requested three shorter instructions on rows 310 and 399.
Sol replaced these 74 instructions and Astra rechecked both versions of all 73 affected questions.
All final pairs passed.
Neither original nor revised GSM8K test questions matched the training questions after case folding and whitespace normalization.
The historical #43 prompt is absent from all four training variants.

### Rendered training data

The d24 check compared all assistant tokens, calculator calls, tool results and supervision masks against the source for every training example before packing.
Each variant retained 757,669 supervised tokens and 23,990 calls, including the original 73 solutions without calls.

| Variant | Total tokens | Mean added tokens per question | Longest conversation in tokens |
| --- | ---: | ---: | ---: |
| Source, once | 1,311,457 | 0 | 490 |
| A | 1,431,030 | 16.00 | 506 |
| B | 1,475,868 | 22.00 | 512 |
| C | 1,551,918 | 32.18 | 511 |
| D | 1,550,816 | 32.03 | 507 |

Use the expanded file **once** in each ABCD mixture.
For the standard-instruction control select B and repeat it four times.
ABCD has 6,009,632 tokens, 106,160 more than four copies of B, a 1.80% difference within the math component.
Both have 3,030,676 supervised tokens and 95,960 calculator calls.
Record the full mixture's actual allocated positions and update counts for each run.

**Length and packing.** A chunk of 511 positions is one recurrent cycle.
The [epoch planner](../nanochat/sft_dataloader.py) accepts up to `cycles * text_length + 1` tokens per episode, including the one-token shift for prediction.
The shortest 4-cycle episode in `4x16:29,12x4:2,24x2:2` has 2,044 positions and holds 2,045 tokens.
On CPU, packing the GSM8K++ component with the three longer drafts restored (519–521 tokens) preserved every target, as did packing the frozen version.
Both checks covered all 29,892 conversations and 3,030,676 supervised tokens.
Use the episode capacity to check truncation. Crossing a cycle boundary is valid.

## Python completion

The local `training_run/smoltalk-python-completion-20261218/frozen/train.parquet` is a draft and is excluded from every current SFT run.
After correcting the SmolTalk Small Plus Python sources, regenerate and verify the adaptations, resolve the open findings and repeat the overlap checks.
Publish the approved conversations as a new HumanEval++ train split, keeping its existing test split held out.
Pin that new revision only for the **Revised mixture with code** run.
It stores one copy of each of 512 conversations sorted by physical SmolTalk row.
Read only `messages` for training and repeat four times when constructing the mixture.
Keep `source_row` and `entry_point` for provenance.
Keep the original SmolTalk conversations in both revised runs, including the source exchanges, so the comparison measures the effect of the additional examples.
The extra examples are separate from the published SmolTalk Small Plus release.

### Prompt and target

Use the unchanged [#43 instruction](../tasks/chatcore.py) followed by the function signature and an English docstring.
The assistant response begins with ```` ```python ```` and ends with three backticks on a line of their own.
The single block contains the same signature and a working body, with no repeated docstring, explanatory prose, tests or usage examples.
The [HumanEval extractor](../tasks/humaneval.py) and grading rules stay unchanged.

In the saved #43 outputs, 149 of 164 Base responses and 144 of 164 stabilized 1023/512 responses already used a single standalone Python block.
Of those, 42 and 66 respectively contained only a docstring as the function body.
Track complete implementations separately from code block compliance.
The [HumanEval review](HUMANEVAL_PLUS_PLUS.md) remains separate from this training data.

### Source selection

A strict search of 1,031,866 SmolTalk exchanges found only nine with a signature followed by a docstring in the request and a single Python block containing a same-named function in the reply.
This pattern search can miss other valid formats.
An initial scan restricted to functions with docstrings of at least 30 characters produced 1,755 candidates after filtering, including 1,670 from `self-oss-instruct`.
To diversify the sources, the final search also considered self-contained functions without docstrings in first replies from the 457,197 shared conversations.
All 512 selected rows match the original and Plus releases exactly and exclude the 3,144 reviewed math rows.
They include 253 from `self-oss-instruct`, 188 from `smol-magpie-ultra-short` and 71 from `openhermes-50k`.
Of these, 449 needed a new docstring and 63 had an existing one.

Of 532 drafted tasks, 13 were excluded for possible behavioral overlap with HumanEval and seven for redundancy or low training value.
Screening used entry points, normalized function bodies, text and code similarity and a review of the operations requested by HumanEval and HumanEval++.
The final set contains no exact entry point or normalized body matches against either reference set.
Semantic overlap remains possible, and this check only covers the added examples.
The local review file records the nearest matches. No benchmark answers or tests were used as training targets.

### Validation and budget

Read back the Parquet rows, extract each implementation with the production HumanEval extractor and run the task-specific tests in an isolated process.
All 512 extracted implementations passed all 1,234 cases, with at least two cases per function.
The adapted functions preserve 441 original bodies and revise 71.
Of the original implementations, 58 failed at least one adapted check, including checks for newly specified boundaries and input mutation.
This count does not estimate the error rate of SmolTalk.
For example, row 373441 counted the letters in animal names, giving 11 for a dog, a cat and a snake. The corrected implementation counts 8 legs.

| Python component | Conversations | Rendered tokens | Supervised tokens |
| --- | ---: | ---: | ---: |
| Stored once | 512 | 69,800 | 29,268 |
| Four training exposures | 2,048 | 279,200 | 117,072 |

The longest conversation has 235 tokens with the d24 tokenizer.
The CPU packing check used 511 text positions per cycle and `4x16:29,12x4:2,24x2:2` on the Python component alone.
It reproduced every supervised token, including the closing fence and assistant end marker, across all 2,048 conversations.
There is no Python development split in this set. The tests validate the targets and provide no measure of model performance.
For local review, open `index.html` beside the `frozen/` directory. See `frozen/summary.json` for checksums and `packing.json` for the packing check.

### Source audit

The December 18 Python audit covers the original SmolTalk Small conversations in both splits.
It used an automated scan of all turns, targeted checks of the source replies and two independent reviews of a uniform sample of 256 training replies containing an explicitly marked Python block.
The reviewers both flagged 88 replies, including 61 with a defect in the main implementation.
Only two of those 88 replies had also been flagged as definite problems by the targeted checks outside the sample.
The identified issues are an incomplete list, and the sample proportions apply only to that population of replies.
See `training_run/smoltalk-python-audit-20261218/README.md` and the offline `index.html` in the same directory for the methods and per-answer evidence.

Of the 512 original replies used for adaptation, 97 had concrete issues, including 49 whose extracted functions passed the adapted tests.
The 97 cases include incorrect examples, alternative solutions and explanations.
In the separate completion targets, 48 issues were fixed in code, 29 disappeared with omitted material and 18 fall outside the new specifications.
Two findings remain open in the local Parquet file.

- [ ] **SmolTalk row 170039.** Test `largest_half_sum` on `[9007199254740992, 9007199254740991]`. Rounding the half sum to a float admits the larger integer. Compare twice the candidate with the integer total for this case.
- [ ] **SmolTalk row 148122.** Clarify the treatment of zero in `is_divisible_by_array`. For a specification that checks only nonzero elements, skip zero before taking the remainder and test `(6, [0, 2])`.

The audit made no changes to either dataset, the training mixture or the graders.
Keep the original test split separate from any training corrections.

## How to measure the change

Start with matched Base runs from the same pretraining checkpoint and optimizer state.
Keep the common SmolTalk subset, MMLU mix, tokenizer, training schedule, loss weighting, random seed and evaluation settings fixed.
Report the actual conversation count, supervised tokens, total training tokens and updates for each run.

| Proposed run | GSM8K++ training per question | SmolTalk | Additional Python completion |
| --- | --- | --- | --- |
| Filtered control | One each of A, B, C and D | Filtered | None |
| Revised mixture | One each of A, B, C and D | Revised | None |
| Standard instruction control | Four copies of B | Revised | None |
| Revised mixture with code | One each of A, B, C and D | Revised | 512 SmolTalk adaptations × 4 |

For a separate data comparison, run the filtered control and revised mixture first, with identical GSM8K++ instructions.
This comparison measures the net effect of including the reviewed conversations, including the extra exposure and training tokens.
It cannot isolate the contribution of `underdetermined` examples or of any one editing rule.
Compare the revised mixture with the standard instruction control to test the four-version mix, which varies both wording and the frequency of calculator cues.
Compare the two revised runs with identical math prompts to measure the effect of adding Python examples.
Measuring the effect of GSM8K++ corrections alone would require a separate original-GSM8K control.
The [#44 and #45 architecture controls](RLM-training/SFT/EXPERIMENTS_TODO.md#plus-data-preflight) all use the revised mixture without additional Python completion examples.
Defer switching to TuluTalk to a separate comparison.

- Freeze the evaluation prompts before training. Use A, B and independently written instructions held out of training that also request the marked final line. Keep the exact [#43 wording](../tasks/chatcore.py) as a historical comparison.
- Score original GSM8K and GSM8K++ separately with the existing grader. Record accuracy, calculator use, readable marked answers, exact final-line compliance and truncation. Compute compliance from saved outputs without changing the grader.
- Use the same test questions and decoding settings within each comparison. Report the 420 GSM8K test questions already used for SFT validation as a separate subset. Keep test scores out of prompt selection.
- Look for improvements on unseen wording as well as the standard instruction. Check general dialogue quality and other ChatCORE tasks before expanding to RLM.
- Keep HumanEval evaluation-only. Track passing tests, parseable code, the requested function and non-empty implementations. The grader receives the original task, including imports.

### Deferred evaluation

- [ ] **TODO · Bare GSM8K and GSM8K++ questions.** Add a separate verifier for responses to questions with no format request. It should recognize a clear final answer in prose, distinguish it from intermediate numbers and flag ambiguous responses for review. Report numerical accuracy separately from voluntary `####` use. Compare paired questions with the instructed prompts and retain the current grader for historical scores. This work can follow the first instructed evaluation.

The [Base](../scripts/chat_sft.py) and [RLM](../scripts/rlm_sft.py) trainers still use the original data loaders.
This document records the proposed work and does not change either trainer or evaluator.
