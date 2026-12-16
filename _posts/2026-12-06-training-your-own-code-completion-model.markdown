---
layout: post
title: "Training your own code completion model"
description: "I fine-tuned DeepSeek-Coder-6.7B on the reth codebase with QLoRA. Exact match on unseen files went from 9.8% to 26.0%, and about half the gain came from learning when to stop."
tags: [Autocompletion Model, Deep Learning, Research, Fine Tuning]
version: Released
release: 06-12-2026
---


I always had this idea of having a personal copilot which writes better code for a specific repo if trained on it. the bigger goal is building a workflow that lets enterprises train or tune their own models, deploy them on-prem, and save a ton. i did all of this on my DGX Spark (GB10).
on that, i tuned a code model on one rust repo to see if i could get my own little copilot out of it, and honestly the most interesting result wasn't the one i expected.

the video snippet here is the real samples from the held-out eval i ran. base model is on the left, tuned one is on the right. tldr is, watch how often the left pane keeps typing past the hole, i mean a good autocomplete model should really know two things, first is it should understand the code structure and the file the user is working on, so it can give the relevant suggestions and other one is stop when it's required, these both became my go to for doing this training run. 

<video autoplay loop muted playsinline width="100%">
  <source src="/images/the-model-knew-the-answer/fim-split-hero.mp4" type="video/mp4">
</video>


i took `deepseek-coder-6.7b-base` as the base model and picked a repo: [reth](https://github.com/paradigmxyz/reth) (paradigm's ethereum execution client, a big and very alive rust codebase), trained a small adapter on that repo, and then checked two things:

1. is it better at autocompleting repo code it has never seen?
2. did it forget how to code in general?

short answer: yes, and no. exact match on held-out reth code went from **9.8% to 26.0%**. and python, which it never saw during training, went *up* a bit too, which is kind of crazy when you think about what tuning actually changes.

but the fun part is *why*. when i dug into the outputs, a big chunk of the base model's "mistakes" weren't mistakes at all. it wrote the right code, and then it just... kept going. about half the total gain came from the model learning where to stop; the other half is real repo knowledge.

let's build it up slowly.

## first, what even is fill-in-the-middle?

normal text generation goes left to right. you give the model some text, it predicts what comes next. fine for chat, but kinda bad for code, right? because when you're in your editor, your cursor is almost never at the end of the file. it's somewhere in the middle. there's code above you and code below you.

so fill-in-the-middle (FIM) gives the model both sides:

```
  the file
  ┌──────────────────────────┐
  │ code above the cursor    │  ← prefix
  ├──────────────────────────┤
  │ ????????????????         │  ← middle (the hole)
  ├──────────────────────────┤
  │ code below the cursor    │  ← suffix
  └──────────────────────────┘
```

and asks it to fill only the hole.

but a language model still reads one long sequence, left to right. so we cheat a little. we rearrange the pieces with some special tokens so the middle comes *last*, so the model can predict it like normal next-token text. this layout is called PSM (prefix, suffix, middle). for deepseek-coder it looks like this:

```
<｜fim▁begin｜>{prefix}<｜fim▁hole｜>{suffix}<｜fim▁end｜>{middle}<｜end▁of▁sentence｜>
```

read it like this: "here's what's before. here's what's after. now write what goes in between, and then say you're done."

that last token, `<｜end▁of▁sentence｜>` (EOS), is the "i'm done" signal. remember it. it's basically the whole story of this post — the model has to emit EOS to stop generating.

## why reth?

there are two reasons.

first, it's big. 1,283 rust files got parsed. enough to train on, enough to test on.

second, it moves fast. crates get renamed, types move around. so a model pretrained on older public code will have stale ideas about where things live. and i thought that's exactly the kind of thing fine-tuning should fix, and exactly the kind of thing that makes generic copilots annoying on real, proprietary codebases.

## the data (and the trap you have to avoid)

ok so here's a classic way to fool yourself.

say you cut 38,000 holes across the repo and randomly put 2% of the *holes* in the test set. now two holes from the same file can land in both train and test. the model basically saw the test file during training, and your score looks amazing for no reason.

so i split by **file**, not by hole:

```
  1,283 parsed .rs files
          │
          ├── train   1,191 files → 36,850 samples
          ├── val        30 files →    862 samples   (pick the best checkpoint)
          └── test       26 files →    888 samples   (never touched until the end)
```

the test files are completely unseen. the training code never even loads them.

then, for each file, we cut holes two ways, exactly 50/50:

- **ast holes**: a whole syntax item — a full syntactic block of rust code, like a full `use` line, a full function, a struct, an impl block, a const, an enum, a type alias. i parse each file with a small rust tool built on `syn` to find these.
- **random holes**: cursor-like cuts. either a **single line** (often starting mid-line, like when you're halfway through typing) or a **multi-line** chunk of 2 to 8 lines.

every hole sits in a window of 8k to 16k characters of real file around it, and the hole can be at most 10% of that window. so the model always has way more context than hole to fill.

## training, the cheap way

the model is a 6.7 billion parameter llama-style transformer. updating all 6.7B numbers is expensive and risks wrecking what it already knows. so i didn't. i used LoRA instead.

**LoRA** freezes the big weight matrices and adds a tiny pair of thin matrices next to each one. only those tiny ones train. with rank `r=64`, a 4096×4096 matrix (16.7M numbers) gets an adapter of about 524k numbers. roughly 32x smaller. 

**QLoRA** goes one step further: the frozen base model is stored in 4-bit (NF4), so it barely uses memory, and it gets unpacked to bf16 only when the GPU does the math. that's how the whole thing fits on a single GPU with 128GB of unified memory. 

one more choice ended up mattering a lot: **the loss only counts the middle and the EOS token.** an average training example is about 2,939 tokens long, but only about 63 of those are the middle + EOS. the model isn't graded on re-reading the prefix and suffix. it's graded only on "fill the hole, then stop", because all we care about is: given the prefix and suffix, can it write the middle?

the main config:

```
  base model      deepseek-coder-6.7b-base, 4-bit NF4, bf16 compute
  lora            r=64, alpha=128, dropout 0.05, all 7 attn + mlp projections
  lr              5e-5, cosine, 100 warmup steps
  batch           8 (1 × 8 grad accum)
  length          4096 tokens max
  epochs          1  →  4,606 steps, ~108M tokens seen
  time            ~65h 50m on one GB10
```

and the validation loss went down at every single checkpoint, no bounce, no overfitting:

```
  step     val loss
   500     0.4908
  1000     0.4739
  2000     0.4564
  3000     0.4470
  4000     0.4418
  4500     0.4414   ← best, this is the adapter i tested
```

![training and validation loss curve, best checkpoint at step 4500](/images/the-model-knew-the-answer/chart_loss_curve.png)

it was still going down a tiny bit at the end, so a second epoch might help (or might start eating into general skill — haven't tried yet).

## how do we judge it?

for the test set, i used two scores:

- **exact match (EM)**: did the model write *exactly* the right text? it's strict. one extra space and it's a zero.
- **edit similarity**: how close was it? 1.0 means identical, 0 means totally different. it's based on how many single-character edits you'd need to turn the output into the right answer.

both models get the same prompts and greedy decoding, max was 256 new tokens.

one caveat i want to be upfront about: neither score compiles or runs the rust. it's text comparison, so a perfectly valid completion with a different variable name scores 0 on EM. that's deliberate. the goal was to measure how closely the model matches the repo's style and structure, and compile checks come next.

then the **"did it forget?"** check: i used HumanEval single-line infilling with 1,033 python tasks. hid one line in a function, asked the model to fill it, then actually *ran the unit tests* and checked pass or fail. every number gets a 95% confidence interval.

the bootstrap: take the 888 test samples, redraw 888 of them at random (with repeats), recompute the scores for both models, and do that 2,000 times. the middle 95% of results is our range. if the whole range for "fine-tuned minus base" sits above zero, the gain is real, not luck.

## results

![base vs fine-tuned on exact match and edit similarity, with 95% confidence intervals](/images/the-model-knew-the-answer/chart_headline_metrics.png)

```
                       base      fine-tuned    gain (95% CI)
  exact match          9.8%      26.0%         +16.2 pts  [+13.9, +18.7]
  edit similarity      34.7%     62.2%         +27.6 pts  [+25.3, +29.7]
```

that's 2.66x more exact matches. and if you look sample by sample, fine-tuning turned **146** misses into exact hits, and went the other way (hit → miss) only **2** times.

by type of hole:

```
  hole type           n     EM base → tuned      edit sim base → tuned
  single line        203    23.6% → 56.2%        34.6% → 75.8%
  multi line         241     5.8% → 18.7%        36.3% → 61.6%
  use (imports)      141     7.1% → 28.4%        24.2% → 62.6%
  type alias          16    31.3% → 62.5%        47.0% → 78.8%
  function           210     4.8% →  9.0%        39.9% → 52.5%
  impl                31     0.0% →  3.2%        41.1% → 54.4%
  struct              19     0.0% →  5.3%        39.6% → 53.2%
  const               19     0.0% →  5.3%        11.1% → 50.6%
  enum                 8     0.0% →  0.0%        29.3% → 31.6%
```

![per hole type: base vs fine-tuned, sorted by gain](/images/the-model-knew-the-answer/chart_bucket_dumbbell.png)

the pattern is pretty clean: **the more the surrounding code pins down the answer, and the more it's about reth-specific names, the bigger the win.**

**single line** is the closest thing to real editor autocomplete, and it's the biggest jump. more than half of them are now exactly right, which matters, because you can actually rely on the tuned model for real autocompletes.

**imports** are pure repo knowledge — given the surrounding code, the model has to know which reth crate actually exports a type. here's a real one. the hole is one `use` line, and the file below uses a `Runtime` type:

```rust
// right answer
use reth_tasks::Runtime;

// base model
use reth_types::Runtime;      // looks plausible. doesn't exist.

// fine-tuned
use reth_tasks::Runtime;      // ✓
```

the base model knows reth crates start with `reth_`, so it guesses, while the fine-tuned one just knows because it's seen the codebase.

![crate import sample: base guesses reth_types, fine-tuned picks reth_tasks](/images/the-model-knew-the-answer/card_03_use_runtime.png)

and another one, where the cursor is literally in the middle of a word:

```rust
use reth_primitive█

// right answer:  s_traits::Account;
// base:          s::{Account, TrieAccount};   // old crate name + an extra type
// fine-tuned:    s_traits::Account;           // ✓
```

see how older reth imported `Account` from `reth_primitives`, and that's probably what the base model saw during pretraining. current reth has it in `reth_primitives_traits`. that's repo drift, and that's exactly what fine-tuning on the current checkout fixes. it's seen the current structure again and again, so it knows the right imports.

![mid-word cursor sample: base imports from the old reth_primitives crate, fine-tuned from reth_primitives_traits](/images/the-model-knew-the-answer/card_05_single_line_account.png)

same drift, different file. `Block`, `BlockBody` and `SignedTransaction` also moved from `reth_primitives` to `reth_primitives_traits`, and the base model is still living in the past:

![workspace trait split sample: base imports Block, BlockBody, SignedTransaction from reth_primitives, fine-tuned from reth_primitives_traits](/images/the-model-knew-the-answer/card_04_use_primitives.png)

## insight: the base model often knew the answer

this is the part that surprised me most.

look at this one. the hole is a 3-line `drop` function:

```rust
impl Drop for ResetClock {
█
}
```

the right answer:

```rust
    fn drop(&mut self) {
        CLOCK.with(|slot| slot.replace(None));
    }
```

the base model wrote... exactly that. character for character. and then it didn't stop:

```rust
    fn drop(&mut self) {
        CLOCK.with(|slot| slot.replace(None));
    }
}

static CLOCK: OnceCell<Option<Rc<RefCell<Clock>>>> = OnceCell::new();

const DEFAULT_STACK_SIZE: usize = 1024 * 1024;

pub(crate) fn with_clock<T>(f: impl FnOnce(&mut Clock) -> T) -> T {
    ...
```

it blew right past the closing brace, which was already sitting in the suffix, and started re-declaring stuff that exists elsewhere in the file. exact match is 0. edit similarity is 0.17. in my editor that's 15 lines of garbage to delete. the fine-tuned model wrote the 3 lines and stopped. dude, that's it.

![the ResetClock drop sample: expected, baseline overrun, and the fine-tuned output side by side](/images/the-model-knew-the-answer/card_01_overrun_drop.png)

so i went through all 888 outputs and measured this properly:

- the base model's outputs are a median **2.29x** longer than the right answer. **405 of 888** are more than 3x too long.
- the fine-tuned model's median is **1.00x**. only 48 are over 3x.
- in **69** samples, the base model wrote the exactly correct middle and then kept typing.

and it's not a one-off. here's a multi-line hole where the base model fills it perfectly and then re-types the nine lines that were already sitting right below the cursor:

![multi-line overrun sample from peers.rs: base re-generates the code already in the suffix](/images/the-model-knew-the-answer/card_02_overrun_peers.png)

now the fair question: how much of the 16.2 point gap is just "learned to stop"?

so i re-scored both models, giving credit whenever the output *starts with* the right answer, extra junk ignored:

```
                    strict EM     "starts with the answer" EM
  base                  9.80%         17.68%
  fine-tuned           26.01%         27.25%
```

so the gap splits roughly like this:

```
  16.2 pts total EM gain
  ├── ~7.9 pts  learned where the hole ends (stopping: 9.8% → 17.7%)
  └── ~8.3 pts  actually knows reth better (crate names, idioms, apis)
```

![output length divided by true length, base smeared right, fine-tuned piled on 1.0x](/images/the-model-knew-the-answer/chart_length_ratio.png)

both halves are real. stopping sounds like the boring half, but honestly it's the half you feel first. an autocomplete that dumps 30 extra lines is worse than one that says nothing. and it's a direct result of that "loss only on the middle + EOS" choice.

in every training step, the model got graded on exactly one thing: fill it, then say you're done.

## did it forget python?

nope. it got a little better.

```
                       pass@1     passed
  base                 88.8%      917 / 1033
  fine-tuned           90.6%      936 / 1033
  gain                 +1.8 pts   [+0.7, +3.1]
```

paired up task by task: 905 both pass, 85 both fail, **31 only the fine-tuned model passes, 12 only the base passes.**

![humaneval infilling: 905 both pass, 85 neither, 31 fixed by fine-tuning, 12 broken](/images/the-model-knew-the-answer/chart_humaneval_matrix.png)

and when you open up the 31 fixes, it's the same story again. the base model writes the right python line and then rambles. on task `90/L1` it wrote the correct `return lst[1] if len(lst) > 1 else None` and then repeated `def next_smallest(lst): ...` **seven times** until it hit the token limit mid-line and broke the syntax. the fine-tuned model wrote the one line and stopped — it learned when to stop.

so a model trained only on rust learned a skill that transfers straight to python: knowing when the hole is done. in ML terms that's **positive cross-lingual transfer** (the exact opposite of catastrophic forgetting), and honestly it's kinda beautiful. the 12 it broke are mostly on the flip side — it learned to stop so eagerly that on a few tasks it returned nothing at all, plus a couple of real logic flips like writing `s[shift:] + s[:shift]` instead of `s[-shift:] + s[:-shift]`. totally fine though, the main goal here was checking that the model didn't lose its general coding capabilities.

## where it's still weak

**whole functions.** EM only went 4.8% → 9.0%. edit similarity went up a solid 12.6 points, so the model is writing much closer code, but writing an entire rust function character for character is a brutal bar. here's an honest failure:

```rust
// right answer
fn local_head(&self) -> Result<B256, PipelineError> {
    let provider = self.factory.provider()?;
    let number = provider.last_block_number()?;
    Ok(provider.block_hash(number)?.ok_or(ProviderError::HeaderNotFound(number.into()))?)
}

// fine-tuned
async fn local_head(&self) -> Result<B256, PipelineError> {
    let provider = self.factory.provider()?;
    provider.last_block_number().map(|number| provider.block_hash(number)?).transpose()
}
```

the good part: it found reth's real `block_hash` method, where the base model made up a `get_header` call. the bad part: it copied `async` from the functions around it (wrong here), and the `?` inside that closure won't compile. this is multi-step type reasoning, and a 6.7B adapter seeing one file at a time isn't there yet. for the next version i'll bump up epochs and give it more cross-file context.

![the local_head sample: expected, baseline with a made-up get_header call, fine-tuned closer but not compiling](/images/the-model-knew-the-answer/card_06_function_failure.png)


## the honest limitations

- **string metrics only on rust.** nothing here runs `cargo check`, which gets into verifiable rewards — compile checks could be a strong reward signal for training, since high edit similarity can still mean broken code.
- **the test set is lopsided.** 888 samples, but from only 26 files, and one file (`peers.rs`) gives 244 of them. the next two give 80 and 68. samples from the same file aren't independent, so the intervals above are a bit too tight. i re-ran the bootstrap resampling *files* instead of samples, and the gain still holds: EM +12.5 to +18.9 pts, edit similarity +21.6 to +30.9 pts. but a bigger, more balanced test split is on the list for the next version.
- **one file of context.** the model only sees the current file. no cross-file lookup of where a type or trait is defined.
- **greedy only.** the headline numbers are the adapter on the 4-bit base. a merged bf16 model and both GGUF quants land within half a point (EM 25.6–25.8%, edit similarity 62.1–62.7%), so quantization doesn't change the story.
- **one epoch.** val loss was still dropping. a second epoch might help, or might start eating into general skill.

## final takeaway

fine-tuning a 6.7B code model on one repo, on one desk-sized GPU, for about 66 hours, nearly tripled exact match on unseen files from that repo, and didn't cost any general coding skill — it actually gained some. but the cleanest lesson is this: a big part of what makes a base model bad at autocomplete isn't that it doesn't know the code. it doesn't know when to stop. teach it that one thing by grading only the middle and the "i'm done" token, and you get about half the win for free. the other half is real repo knowledge, and that's the half that keeps growing with more data and better context.

next up (if i get to it):

- compile-check the rust outputs with `cargo check`, so i can stop guessing whether "close" means "works"
- go after whole functions, probably by feeding in cross-file signatures
- a bigger, fairer test split

## try it

the adapter is on hugging face at [jyosalabs/Reth-FIM-6.7B](https://huggingface.co/jyosalabs/Reth-FIM-6.7B), and GGUF builds (q4_k_m ~4 GB, q8_0 ~7 GB) for ollama / llama.cpp / lm studio are at [jyosalabs/Reth-FIM-6.7B-GGUF](https://huggingface.co/jyosalabs/Reth-FIM-6.7B-GGUF). the numbers and charts are on the [research page](https://jyosalabs.ai/research/).

see you in the next one.

*Fine-tuning, Code Models, FIM, QLoRA, Evals*
