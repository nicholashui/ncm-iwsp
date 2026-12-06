# From-zero iWSP training of an NCM model on MiniMind data: a source-cited study

**Status:** research / study only. No training was started, no Kaggle job was submitted, no PR was opened or merged, and `nicholashui/ncm-gpt1` was not modified.  
**Date:** 19 November 2026 (Hong Kong time, UTC+8).  
**Requested sources:** [csinva/weight-space-programming-autoresearch](https://github.com/csinva/weight-space-programming-autoresearch), iWSP paper [arXiv:2611.18114](https://arxiv.org/abs/2611.18114) ([HTML](https://arxiv.org/html/2611.18114)), “Weight-Space Programming Doesn’t Need Transformers” [arXiv:2611.22055](https://arxiv.org/abs/2611.22055), NCM paper [arXiv:2610.14162v1](https://arxiv.org/html/2610.14162v1), official NCM code [HazyResearch/ncm](https://github.com/HazyResearch/ncm), local `ncm-gpt1` tree (read-only), MiniMind [jingyaogong/minimind](https://github.com/jingyaogong/minimind) and [jingyaogong/minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset).

Repos were cloned or read at these commits (commit timestamps converted to Hong Kong time):

| Artifact | Commit / identifier | Hong Kong time |
| --- | --- | --- |
| `csinva/weight-space-programming-autoresearch` (`main`) | `4f8eb61580fe9aa307c868d0bdd86914e673ef1f` | 17 Nov 2026, 00:19 HKT |
| `effl-lab/Weight-Space-Programming` (companion paper’s official code) | `51ce8acf253106cda939d855a5307783d1bd0b6c` | 18 Nov 2026, 12:15 HKT |
| `jingyaogong/minimind` (`master`) | `cc9629e5f464ef46ef9411bfac916364e0a6dff1` | 18 Nov 2026, 23:08 HKT |
| `HazyResearch/ncm` | `c70274273f489abc73832b2b98584a8483b6b203` | 14 Oct 2026, 17:13 HKT |
| Hugging Face dataset `jingyaogong/minimind_dataset` | SHA `312afb4f76391145c6902f765bb51691c09a12f5` (`lastModified` 9 Apr 2026, 16:27 HKT) | API snapshot this turn |
| Local `/workspace/ncm-gpt1` | working tree **without** a `.git` directory; architecture numbers taken from its `README.md` and `config/gpt1.yaml` | read-only |

Local clones used for this study live under `/workspace/iwsp-ncm-study-src/` (not inside `ncm-gpt1`). Full paper PDFs were downloaded from arXiv and extracted with `pdftotext`.

---

## Executive summary

Interpretable weight-space programming (iWSP) can, in the published experiments, hand-write compact transformers or feature extractors **without gradient descent**, then iterate from a fixed evaluator and audit interpretability. That is a real method, and the requested GitHub repo is its official code. It is **not** a recipe for training a 12-layer / 768-dim NCM language model from scratch on a corpus.

The repo `github.com/csinva/weight-space-programming-autoresearch` **is** the official code for Mehta et al., “Interpretable weight-space programming builds transparent transformers and brain encoding models” ([arXiv:2611.18114](https://arxiv.org/abs/2611.18114)). Its Python package name is `interpretable-weight-space-programming`. It does **not** implement Next-Concept Modeling, a VQ-VAE, MiniMind data, or open-ended language-model pretraining. Successful transformer runs start from a **3-layer, width-64** GPT-style net (`experiments/evolve/interpretable_transformer.py`) and write weights in closed form. Algorithmic tasks reach 100% hidden accuracy (26/26 Opus runs). The only strong published NLP number is **87.3% hidden accuracy on TREC** (Opus, official 500-example test set). NLP models stay near **~190,000 parameters**. The paper’s own limitation is explicit: “Programming deep hierarchical representations without backpropagation remains an open problem.”

The related paper “Weight-Space Programming Doesn’t Need Transformers” ([arXiv:2611.22055](https://arxiv.org/abs/2611.22055); code [`effl-lab/Weight-Space-Programming`](https://github.com/effl-lab/Weight-Space-Programming)) is a **different** system (Ok & Lee, POSTECH). When writers may design the architecture, they abandon Transformers for sparse fact tables (up to **54.4%** ARC test accuracy). The authors state that written models “learn no representations of their own,” and that asking only for “a language model that continues text” yields lower, inconsistent results. That paper also does not train NCM or use MiniMind.

A full NCM-GPT1-scale model is the wrong first iWSP experiment. Local `ncm-gpt1/README.md` reports **measured** (CPU instantiation, no training) parameter counts of **92.28M (tokenizer) + 101.69M (generator)** for `config/gpt1.yaml` (23 residual VQ **levels**, not 23 transformer layers; encoder depth 0, decoder depth 1; generator 12×768×12). That is about **500–1,000×** the size of iWSP’s NLP transformers and many orders of magnitude above the median 166-parameter algorithmic models. The official NCM paper trains both stages **with AdamW / backpropagation** (Appendix C, Tables 5–6).

The recommended first experiment — **not run in this study** — is a **new, much smaller** NCM, trained from random initialization, on packed `pretrain_t2t_mini.jsonl` only, using an iWSP agent loop (propose → write weights in code → eval on a fixed packed validation split → audit → iterate). Suggested pilot name: **`NCM-MiniMind-iWSP`** (pilot suffix optional). Do **not** call it NCM-GPT1, do **not** resume NCM-GPT1 checkpoints, and do **not** divert the existing BookCorpus Kaggle gradient run. A compact pretokenizer (byte/char or a small vocab) is probably required for the agent to actually write the VQ-VAE embeddings; keeping a frozen GPT-2 BPE **and** a writable 50,304-row embedding table is in tension with iWSP. Success should be defined as beating a frozen unigram / random-init baseline on reconstruction and per-level cross-entropy, plus passing an iWSP-style interpretability audit — not matching MiniMind-3 or NCM-GPT1 quality.

Biggest blockers: (1) no published evidence that iWSP can program a deep residual VQ hierarchy or a corpus LM; (2) parameter scale of 12L/768 NCM; (3) Chinese is costly under a frozen GPT-2 pretok (prior estimate ~2.3–2.6 tokens/character; not re-measured this turn); (4) MiniMind dataset is dual-licensed Apache-2.0 **and** CC-BY-NC-2.0; (5) API cost of a serious search is non-trivial (iWSP paper: about **$17,500** list price across all experiments; algorithmic/NLP Opus alone **$449** for 34 runs). Nicholas still needs to approve any run, compute budget, model name, and pretok deviation before anyone launches an agent or a GPU job.

---

## (A) What the csinva repo actually does

### A.1 Identity: this repo is iWSP, not a generic “WSP autoresearch” toolkit for LMs

The README title, badge, and BibTeX all point at [arXiv:2611.18114](https://arxiv.org/abs/2611.18114). The paper’s PDF header also prints `github.com/csinva/weight-space-programming-autoresearch`. The project metadata in `pyproject.toml` is:

- `name = "interpretable-weight-space-programming"`
- `description = "Agents that write interpretable models by hand, with no training"`
- MIT license, `requires-python = ">=3.10"`
- Dependencies include `torch`, `transformers`, `datasets`, `scikit-learn`, neuroimaging stacks (`nibabel`, `xarray`), etc. There is **no** NCM, VQ-VAE, or MiniMind dependency.

The README states the method in one paragraph: an LLM agent “builds the model by writing its weights and features directly in code, and training is not allowed. At each iteration the agent sees only a single validation score.” The repo “holds the code, agent prompts and full logs behind the paper.”

This is important for mapping: **the user-requested repo and the iWSP paper are the same system.** The Ok & Lee paper and `effl-lab/Weight-Space-Programming` are a separate line of work (Section B).

### A.2 What was actually built (domains, not a corpus LM)

From the repo README “Results” table and paper Sections 3–4:

| Domain | What the agent writes | How it is scored | Headline published result |
| --- | --- | --- | --- |
| 13 algorithmic tasks (addition, sort, GCD, …) | Every weight of a small causal transformer | Exact-match accuracy of autoregressive string output on a **visible** set of 200 examples; then a **hidden** set of 2,000 new examples | All 26 Opus runs reach **100% hidden accuracy** (`README.md`; paper Table A2: 26/26 Opus, 25/26 Sonnet, 25/26 Haiku) |
| 4 NLP classification tasks (TREC, SST-2, MRPC, SNLI) | Same style of hand-written transformer | Exact-match of a 1-token class label; hidden set = official test split | Opus **87.3%** hidden accuracy on TREC; “well above a majority baseline on 3 of 4 tasks, with no gain on paraphrase detection” (`README.md`; paper §3) |
| Visual cortex (LAION-fMRI, zero-shot NSD) | Interpretable **features**; a **ridge regression** is then fit by the evaluator | Pearson correlation | Beats seven interpretable baselines on NSD (early 0.443 vs 0.400; ventral 0.317 vs 0.256) |
| Story-listening fMRI | Features + ridge | Pearson correlation | Position features alone lift correlation 0.067 → 0.104 and expose an edge-of-scan confound |
| Auditory ECoG | Interpretable raw-waveform features + ridge | Pearson correlation | 0.074 vs Whisper 0.082 vs textbook 0.059; combined 0.087 |

The repo also contains:

- `experiments/nl-bottleneck/`: 200-word description → fresh agent rebuilds the model (the interpretability “text bottleneck”).
- `experiments/systematic-tests/`: tests whether Opus 5.5 can predict the effect of editing a **real** model’s weights (“over 420 edits, the answer is mostly no”).
- `experiments/mona-lisa/`: a 16-layer convnet whose weights, laid out as tiles, form the Mona Lisa and classify MNIST **with no training** (96.17% with 4.0M weights, 97.48% with 64M; a trained linear classifier gets 92.55%). Every weight is “a painting pixel, a hand-written constant, or a painting pixel nudged by a stored training digit” (`experiments/README.md`). This is a curiosity / existence proof, not LM pretraining.

None of these experiments download a pretraining corpus and minimize next-token or next-concept cross-entropy by writing weights. The closest NLP setting is **short, padded, character-level classification** (80-character sentences), not language-model pretraining.

### A.3 Default architecture, initialization, and how weights are written

File: `experiments/evolve/interpretable_transformer.py`.

- Class `SimpleTransformer`: default `d_model=64`, `n_heads=4`, `n_layers=3`, `d_ff=256`, `max_seq_len` taken from the task (at least 16). Token and position embeddings, pre-LN residual blocks, causal attention, ReLU MLP, tied-style linear head (`bias=False`).
- `write_weights(model, task)` is the hook the agent fills in. The **default implementation** does `torch.manual_seed(0)` and **returns without assigning weights**, i.e. it leaves **PyTorch random initialization**. The comment says this is expected to get “~0% accuracy.”
- `build_model()` constructs the net, calls `write_weights`, then `model.eval()`.
- The agent **may change the architecture** (depth, width, heads, FF size) and hard-code constants, attention circuits, and lookup tables (`experiments/evolve/program.md`; paper §2).
- Forbidden: “any kind of training, gradient descent, optimizer step, fitting loop, or backprop”; “Download or read existing weights from any pre-trained models”; computing the answer outside the network with Python (`program.md`).

So initialization is: **random PyTorch init, then overwritten in closed form by agent-written code.** There is no pretrained starting point in the transformer experiments. (The Ok & Lee paper separately studies writing on top of pretrained checkpoints; that is not what this repo’s evolve harness does.)

### A.4 Tasks, vocabularies, and evaluation

File: `experiments/evolve/src/task.py`. Every task is **character-level**. `TASK_REGISTRY` (also listed in `launch_claude.py`) is:

- Algorithmic / “easy” or “harder”: `addition-five-digits`, `multiplication-five-digits`, `sort-five-digits`, `digit-counting-10`, `parity-upto10-bits`, `boolean-circuit-5-bits`, `linear-interpolation-two-points`, `word-reversal-3x3`, `gcd-three-digits`, `decimal-to-binary-8bit`, `edit-distance-8`, `smallest-prime-factor`, plus `date-normalization` (grouped as “real” with the NLP tasks). Vocabularies are tiny (digits and a few symbols; word-reversal uses `a–z`). Prompt lengths are typically 4–18 characters.
- NLP / “real”: `sentiment-sst2` (Hugging Face `stanfordnlp/sst2`, train split, vocab `a–z` plus space/`'`/`_`/`=`/`0`/`1`, prompt padded to 81 chars), `paraphrase-mrpc` (`nyu-mll/glue`/`mrpc`), `nli-snli` (`stanfordnlp/snli`), `trec-coarse` (`CogComp/trec`). Answers are a single label character.

Evaluation (`experiments/evolve/src/eval.py`):

- `autoregressive_generate`: greedy argmax, one token at a time.
- `evaluate`: `n_samples=200` by default, `seed=0`, exact string match. This is the **visible** metric the agent sees.
- Hidden evaluation is separate: `heldout_fresh_seed.py` (algorithmic, 2,000 new examples) and `heldout_trec.py` (official TREC test split). Logged Opus TREC official-test scores in `experiments/runs/opus55/heldout_trec.json` are **0.868** and **0.878** on 500 examples (mean **0.873**, matching the paper’s 87.3%).

There is **no** cross-entropy, bits-per-byte, generative perplexity, or reconstruction metric in this harness.

### A.5 The agent loop (exactly)

Driver: `experiments/evolve/launch_claude.py`.

1. `setup_run.py` creates `experiments/runs/<model>/<task>-<model>-s<seed>/` with a **local copy** of `interpretable_transformer.py` and **symlinks** to `program.md` / `src/` (the agent must not edit the symlinks).
2. A headless Claude Code session (`claude -p`, models `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`) is started in **restricted** mode. Allowed tools: `Read,Edit,Write,Glob,Grep,Bash`. The only permitted shell command is `uv run interpretable_transformer.py --task <task>` (CPU by default in the first-session prompt).
3. The agent edits `write_weights` / the architecture, runs eval, appends a row to `results/overall_results.csv` (`task,accuracy,status,model_shorthand_name,n_params,description`), and snapshots the file under `interpretable_transformers_lib/`.
4. Target iteration counts: **30** (easy), **40** (harder), **50** (real). Up to 25 Claude sessions; stop after two consecutive sessions that add no rows. Session timeout is 6 hours.
5. Paper §3: two seeds × three Claude models × 17 tasks, “about 1,340 iterations per LLM (about 39 per run).” Table A2: Opus 1,334 / Sonnet 1,341 / Haiku 1,338 iterations over 34 runs.

Post-hoc audits (because “the harness cannot stop the agent’s own Python from training”):

- `audit_runs.py` — scan code for training.
- `audit_data_use.py` — rerun `write_weights` on **altered** task data; weights must be unchanged.
- `audit_transcripts.py` — inspect session logs.
- Text-bottleneck rebuild: describe the best model in ≤200 words; a fresh session rebuilds it from that text alone. “All rebuilt models of the 13 algorithmic tasks reach 100% hidden accuracy, and rebuilt NLP models lose about 1.4 points of hidden accuracy on average” (`README.md`; paper §3).

Table A2 also reports that a subset of Sonnet iterations had weights that **depended on labels** (50) or inputs (34) and were excluded; Opus and Haiku had 0 such cases among checked iterations.

### A.6 Compute and cost (paper, not estimated here)

Paper §2: “In total, the paper’s experiments cost about $17,500 at API list prices, including estimated exploratory runs (Table A7).” Table A7 states these are **agent API list prices, not counting the compute for running models and fitting ridge regressions.**

Selected rows from Table A7:

| Experiment | Cost at API list price |
| --- | --- |
| Algorithmic/NLP, Claude Opus 5.5 (34 runs) | $449 |
| Algorithmic/NLP, Claude Sonnet 5.5 (34 runs) | $102 |
| Algorithmic/NLP, Claude Haiku 5.5 (34 runs) | $71 |
| Algorithmic/NLP, exploratory runs | about $1,240 (estimate) |
| Rebuild algorithmic/NLP models from descriptions, Opus 5.5 | $60 |
| Visual cortex search, Gemini 4 Carbon | $539 |
| Visual cortex exploratory runs | about $4,500 |
| Story-listening fMRI searches, Claude Opus 4.7 | about $3,000 (estimate) |
| Story-listening fMRI exploratory | about $6,000 (estimate) |
| ECoG searches, Claude Opus 4.7 | about $1,540 (lower bound) |
| **Total** | **about $17,500** |

Transformer evals in the published harness are cheap (200 short character strings; the launch prompt tells the agent to run on **CPU**). Brain searches are “slow and costly, requiring hundreds of candidate evaluations and a large token budget” (Limitations).

### A.7 What this repo never does (directly relevant)

Opened and checked: README, `experiments/README.md`, `experiments/evolve/*`, `pyproject.toml`, task/eval sources, and run logs under `experiments/runs/{opus55,sonnet55,haiku55}/`.

The repo does **not**:

- Train or program a language model from a pretraining corpus (no OpenWebText, BookCorpus, MiniMind, or similar).
- Implement a VQ-VAE, residual vector quantizer, or coarse-to-fine generator.
- Support NCM, or any model with a 50k BPE vocabulary and context 512 as a written-weight target (the default net is 3×64 with a character vocab).
- Provide a gradient trainer that one could “just swap” for iWSP (training is forbidden by design).
- Document a Kaggle / multi-GPU pretraining recipe.

**Surprise, stated plainly:** if the hope was that `csinva/weight-space-programming-autoresearch` already contains a from-scratch LM or NCM training loop, it does not. It is an interpretability / scientific-encoding research harness for small, hand-written models.

A caveat on the hosted toy-examples report (`analyze/toy_examples/report.html`, also at https://csinva.io/weight-space-programming-autoresearch/analyze/toy_examples/report.html): it warns that **early** SST-2 / MRPC / SNLI visible-set numbers were affected by an evaluation flaw (the 200 eval examples were sampled from a 2,000-sentence pool the agent could read; one SNLI run even logged in-sample logistic regression). The **paper** moves NLP hidden evaluation to official test splits and audits for fitting. This study therefore cites the paper / `heldout_trec.json` for TREC, and does not treat the HTML report’s raw visible scores as official hidden accuracy for SST-2 / MRPC / SNLI. The paper does not tabulate those three hidden percentages in text (they appear in Figure 2a / Figure A1); the only numeric NLP hidden accuracy given in Table A2 is TREC.

---

## (B) iWSP versus the csinva repo versus “WSP doesn’t need Transformers”

### B.1 iWSP paper protocol (Mehta et al., 2611.18114)

Section 2 defines iWSP as weight-space programming **plus** an interpretability requirement, enforced by prompting and by a separate auditing agent.

Shared loop (Fig. 1 and §2):

1. A frontier coding agent gets a prompt, a starting file, and a **non-editable** evaluator.
2. Training is forbidden, including optimizers, fitting loops, and downloading pretrained weights.
3. The agent writes a model, is scored on a **visible** set, and revises for a fixed number of iterations.
4. After the search: constraint audit, data-dependence check, **hidden-set** eval, and the 200-word describe-and-rebuild test.

Two evaluator regimes, which must not be confused:

- **Algorithmic / NLP:** the written network **is** the answerer. No readout is trained. Metric = exact-match token-by-token accuracy.
- **Brain encoding:** the agent writes a feature map \(f(x)\). The **evaluator** then fits a **ridge regression** \(W\) from features to recorded responses and returns Pearson correlation. Feature count is capped (candidates with 10,000 or more features are rejected). This is still “no backprop on the written model,” but it **is** a trained linear readout inside the evaluator.

Default transformer described in §2: “a small GPT-style transformer, with three layers of width 64 by default.” That matches `SimpleTransformer`.

Scale of successful written models (§3, Fig. 2):

- Algorithmic runs reach 99% visible accuracy within the first tenth of iterations, then compress from about **3,400** parameters to about **200**.
- Median size of the smallest model that reaches 100% visible accuracy: **166** (Opus), **41,600** (Sonnet), **100,000** (Haiku).
- NLP runs plateau after about 75% of iterations and “stay near **190,000** parameters.”

Limitations (§6), quoted in substance and important for NCM:

- Agents “do not invent genuinely new computational principles”; they combine known motifs (textbook algorithms, Gabor filters, etc.).
- “The discovered models rely on **shallow motifs rather than deep, multi-layer hierarchies**.”
- Brain models are “parallel banks of one- or two-stage computations into a linear readout,” and “NLP transformers stack only a few rule-based stages.”
- **“Programming deep hierarchical representations without backpropagation remains an open problem,”** which the authors say likely explains why iWSP trails deeper models on harder language tasks and ventral visual cortex.
- Search is slow and costly.

There is **no** from-scratch language-model pretraining protocol in this paper: no corpus packing, no tokenizer training, no next-token or next-concept CE, no 12-layer residual hierarchy.

### B.2 Mapping: iWSP paper vs csinva repo

They match. The repo is the paper’s code, prompts, audits, and full run logs. Differences worth noting:

- Brain visual-cortex search uses a **separate** harness (`experiments/vision/`) and Gemini 4 Carbon, not `launch_claude.py`.
- Story-fMRI and ECoG “do not isolate in a sandbox and instead rely on the prompt with a post-hoc audit” (paper §2).
- The evolve `program.md` checked out in the repo still has a placeholder task name `` `nli-snli` ``; `launch_claude.py` rewrites that string per run.
- Exploratory / early runs exist in `experiments/runs/may15/` and are called out in the hosted report; the paper’s headline numbers are the audited later runs.

### B.3 “Weight-Space Programming Doesn’t Need Transformers” (Ok & Lee, 2611.22055)

This is **not** the same system. Official code: [github.com/effl-lab/Weight-Space-Programming](https://github.com/effl-lab/Weight-Space-Programming) (cloned this turn at `51ce8acf`). Project page: https://wsp-no-transformer.github.io/. It cites Takehi et al. 2026 (“Sparks of Weight-Space Programming”) as the WSP definition, just as the iWSP paper’s §2 cites “weight-space programming,51.”

Protocol (paper §2, Table 1):

- Main benchmark: **3,530** ARC-Easy + ARC-Challenge four-option science questions.
- Writer sees only **ten** labeled training examples (five Easy, five Challenge), plus a sandbox. No test accuracy during a run.
- Two regimes: (i) write weights of a **fixed released architecture** from **random initialization**, or write every weight of a provided two-layer Transformer; (ii) **free design** of architecture + build script + plain-text knowledge files, compiled into tensors on **CPU**.
- Lineages: later generations refine the parent’s best validation model.
- Writers: Claude Opus 5.5, GPT-6.1 Sol, GPT-6 Astra.

Headline results (README / paper abstract):

- Free to design, all three writers build a **sparse table of written facts** queried by a fixed procedure, up to **54.4%** ARC test accuracy (Opus last generation).
- An LLM-designed model beats the most accurate released Transformer the same LLM wrote, using about **1,800×** fewer parameters.
- The authors’ associative-memory model is up to **17×** faster on a GPU than a same-sized Transformer (measured on an RTX 3090, §8).

Text generation (§7.3, Table 8): when asked to produce text (SQuAD span extraction; SciQ one-word-at-a-time answers), Claude Opus 5.5 **still** designs lookup tables. “Generation here means reading out a stored answer.” SQuAD F1 42.3 (LLM-designed) vs 33.2 (written Transformer) vs 16.1 (Transformer trained by gradient descent on all usable training items). This is retrieval, not corpus language modeling.

When “no task is named and we ask only for a language model that continues text, runs differ in structure and score lower. Each writer guesses how the model will be tested and designs the structure for that guess” (§7.4). Details are deferred to Appendix F.4; the main-text claim is enough to say **they did not demonstrate from-scratch LM pretraining**.

Limitations (§8), directly on point:

- “The multiple-choice and SciQ table models … answer by recalling facts the LLM wrote. None chains facts across steps or composes a long answer.”
- “Written models store what the LLM states and **learn no representations of their own**.”
- “A natural next step is weight-space programming that builds representations and acquires knowledge beyond the facts a writer can state.”
- The claim that “WSP does not need a Transformer” applies to “how current LLMs write weights from **random initialization without running on data**.”
- Pretrained LLMs “remain more accurate; the claim concerns which structure to build when writing weights” (abstract).

### B.4 Side-by-side

| | iWSP (Mehta et al. + csinva repo) | WSP, no-Transformer (Ok & Lee + effl-lab repo) |
| --- | --- | --- |
| Goal | Interpretable models for science / small algorithmic & NLP tasks | Which **architecture** to write when there are no gradients |
| Typical written object | Small transformer circuits, or explicit feature banks + ridge | Sparse concept/fact tables + a fixed lookup procedure |
| Training | Forbidden for the written weights; ridge **is** fit in brain eval | Forbidden; ten labels only; CPU compile of written text |
| Hidden / test protocol | Visible 200, then hidden / official test; 200-word rebuild audit | ARC test 3,530; lineage validation without leaking test acc |
| LM from scratch? | **No** | **No** (continuation-LM prompt underperforms and is inconsistent) |
| NCM / VQ-VAE / MiniMind? | **No** | **No** |
| Implication for a 12L NCM | Paper itself calls deep hierarchy-without-backprop an **open problem** | Writers prefer tables over Transformers; tables do not learn a residual code hierarchy |

iWSP remains the **primary method** requested for this study. The Ok & Lee paper is a caution: if the agent is free to change architecture, it may abandon NCM’s transformer+VQ structure entirely and write a lookup table, which would no longer be an NCM model. A from-zero NCM experiment must **pin the NCM architecture** (as iWSP’s evolve harness pins “a transformer,” while still allowing hyperparameter changes) and reject table-only solutions that bypass the VQ hierarchy.

---

## (C) MiniMind data plan

### C.1 What to use, and what not to use

This agrees with the earlier gradient-from-scratch MiniMind study, re-checked against the current MiniMind repo (`cc9629e5`, 18 Nov 2026 23:08 HKT) and the Hugging Face dataset card.

**Use only the pretrain split.** MiniMind’s own main-branch recipe is staged `pretrain_t2t` + `sft_t2t` + `rlaif/agent_rl` (`README_en.md` § “Note: Brief Introduction to Each Dataset” and the training-combination notes around lines 540–542). For **this** from-scratch NCM pretraining effort, do **not** mix SFT, DPO, RLAIF, or tool-dialogue into the pretrain stage. Those files are instruction or preference data (`sft_t2t*.jsonl` already “have a portion of Tool Call samples mixed in”).

Start the pilot with the mini pretrain file; consider the full pretrain file only if a later, approved scale-up happens.

### C.2 Files, exact sizes, formats, recommended lengths

Source of sizes: Hugging Face Hub API `https://huggingface.co/api/datasets/jingyaogong/minimind_dataset/tree/main` (LFS `size` fields), this turn. README rounded sizes are from `minimind/README_en.md` lines 492–513.

| File | Exact LFS size | README rounded size | Role for this study |
| --- | --- | --- | --- |
| `pretrain_t2t_mini.jsonl` | **1,241,043,656 bytes** (1.156 GiB; 1.241 GB decimal) | 1.2 GB, marked essential | **Pilot pretrain only** |
| `pretrain_t2t.jsonl` | **8,275,074,893 bytes** (7.707 GiB; 8.276 GB decimal) | 10 GB | Full pretrain only after a successful pilot; README’s “10GB” is a rounding, not the LFS size |
| `sft_t2t_mini.jsonl` | 1,739,201,170 bytes | 1.6 GB | **Do not use** in pretrain |
| `sft_t2t.jsonl` | 14,096,018,369 bytes | 14 GB | **Do not use** in pretrain |
| `dpo.jsonl` | 53,653,322 bytes | 53 MB | **Do not use** in pretrain |
| `rlaif.jsonl` | 23,754,740 bytes | 24 MB | **Do not use** in pretrain |
| `agent_rl.jsonl` / `agent_rl_math.jsonl` | 82,036,930 / 18,372,683 bytes | 86 / 18 MB | **Do not use** in pretrain |
| LoRA extras (`lora_exam.jsonl`, `lora_identity.jsonl`, `lora_medical.jsonl`) | present on the Hub | not needed | **Do not use** in pretrain |

Pretrain format (`README_en.md` §Ⅱ), short `{"text": "..."}` paragraphs, Chinese–English mixed. Examples in the README are single short paragraphs, e.g. `{"text": "如何才能摆脱拖延症？治愈拖延症并不容易，但以下建议可能有所帮助。"}`. The files themselves were **not downloaded** in this study, so sentence-length histograms were not re-measured.

MiniMind’s **own** tokenizer recommendations (tokens under `minimind_tokenizer`, **not** GPT-2):

- `pretrain_t2t_mini`: `max_seq_len ≈ 768`
- `pretrain_t2t`: `max_seq_len ≈ 380`
- MiniMind-3 architecture table (`README_en.md` ~line 573): vocab **6400**, `n_layers=8`, `d_model=768`, 64M dense parameters, `max_pos=32768`. Historical MiniMind-2 used 16×768. Context lengths 340 / 768 appear in older MiniMind writeups; the current main branch documents 768 / 380 as recommended **training** `max_seq_len` values.

**Do not adopt** MiniMind’s 6,400-token vocabulary or its 340/768 context lengths for an NCM model that is meant to stay in the NCM-GPT1 family (context 512, GPT-2 pretok). That prior conclusion still holds for a **gradient** from-scratch NCM. For **iWSP**, Section D discusses a justified, approval-gated exception for a *pilot-only* compact pretok, because a writable 50,304×d embedding is not realistic for an agent.

### C.3 Languages, packing, and the GPT-2 pretok cost

- Chinese is **allowed** for this new from-scratch model (unlike a “keep NCM-GPT1 English BookCorpus resume” path).
- MiniMind claims its own tokenizer gets about **1.5–1.7 Chinese characters/token** and **4–5 characters/token** on pure English (`README_en.md` lines 516–517; same text is on the Hugging Face dataset card).
- Under a **frozen GPT-2 pretokenizer**, a prior NCM MiniMind study estimated about **2.3–2.6 tokens per Chinese character**, so a 512-token window holds only about **200–220 Chinese characters**, versus roughly **2,300–2,800 English characters**. **This ratio was not re-measured this turn** (the study environment did not have `transformers` / GPT-2 installed). Treat it as a **prior estimate**, and re-measure on a sample of `pretrain_t2t_mini.jsonl` before any run.
- MiniMind pretrain samples are short paragraphs. Padding each sample alone to 512 would waste most of the window. **Pack** short paragraphs into full windows. The existing packer is `ncm-gpt1/utils/data.py`:`pack_documents` (read-only reference): encode, append EOS, pack/pad to length `L`; optional `respect_sentences=True` starts a new window when the next sentence would overflow (a sentence longer than `L` is packed by tokens). For short MiniMind paragraphs, packing multiple texts into one 512 (or shorter pilot `L`) window is the right default; if a later corpus includes books, keep sentence-boundary packing.

A concrete data-prep recipe (to be run only after approval; not executed here):

1. Download **only** `pretrain_t2t_mini.jsonl` (commands below). Do not `git clone` the entire 72 GB `usedStorage` dataset blob.
2. Hold out a validation slice **by document** (e.g. last 1% of lines, or a hashed ID split) **before** packing, so packed windows do not leak a paragraph into both splits. (Exact split fraction is a decision for Nicholas; 1% of the mini file is a reasonable default.)
3. Encode with the chosen pretok, append EOS, pack to `L` (512 for a full-scale NCM; **64 or 128 for the iWSP pilot**). Cache packed tensors (`packed_windows.pt` style), as NCM-GPT1 already does for BookCorpus.
4. Record token counts, packing efficiency (non-pad fraction), and Chinese vs English characters/token on the packed cache.

### C.4 Download commands and licenses

Documented locations (`README_en.md` line 485; dataset `dataset.md` just says to place files in `./dataset`):

- Hugging Face: https://huggingface.co/datasets/jingyaogong/minimind_dataset/tree/main
- ModelScope: https://www.modelscope.cn/datasets/gongjy/minimind_dataset/files

Suggested commands (from Hub conventions; the MiniMind README itself tells you to download individual files from those pages rather than cloning everything):

```bash
# Hugging Face (one file)
huggingface-cli download jingyaogong/minimind_dataset pretrain_t2t_mini.jsonl \
  --repo-type dataset --local-dir ./dataset

# or
hf download jingyaogong/minimind_dataset pretrain_t2t_mini.jsonl --repo-type dataset --local-dir ./dataset
```

**Licenses, flagged for approval:**

- MiniMind **code** is Apache-2.0 (`minimind/README_en.md` § License; `LICENSE` in the repo).
- The **dataset card** lists **both** `apache-2.0` and `cc-by-nc-2.0` (`minimind_dataset_card.md` YAML; HF API `cardData.license` and tags). The English README states that published data “adhere to Apache-2.0, CC-BY-NC-2.0, and other related license requirements,” and that SFT sources include community sets under those licenses. The card does **not** cleanly say which **file** is under which license. CC-BY-NC-2.0 is a **non-commercial** license. Anyone planning a public or commercial model from this mix needs a license review; this study does not give legal clearance.

### C.5 Naming

The user previously named a MiniMind-data NCM model **NCM-MiniMind**. Official gradient BookCorpus model remains **NCM-GPT1** — do not rename it. For the iWSP path, use a distinct name, recommended: **`NCM-MiniMind-iWSP`** (plus a `-pilot` suffix on the first config). Do not store artifacts in the NCM-GPT1 repo or reuse its `gpt1` / `kaggle` run directories.

---

## (D) Proposed from-zero iWSP training loop for NCM

### D.1 Feasibility of the full 12L / 768 / 23-level model

**Not realistic as a first — or likely even a second — iWSP experiment.**

Measured parameter counts, from `ncm-gpt1/README.md` (“数字是在 CPU 上實例化官方模組後量到的，沒有做完整訓練”):

| Config | Context L | VQ levels | Codebook | Tokenizer params | Generator params |
| --- | ---: | ---: | ---: | ---: | ---: |
| `config/smoke.yaml` | 16 | 4: `[1, 4, 8, 16]` | 64 | **58,576 (0.06M)** | **32,992 (0.03M)** |
| `config/gpt1.yaml` (NCM-GPT1) | 512 | 23 perfect squares to 512 | 4096 | **92,276,480 (92.28M)**; non-embedding 72.76M | **101,688,854 (101.69M)**; non-embedding 101.38M |

Clarification of “23-layer VQ-VAE,” which is easy to misread: in `config/gpt1.yaml` and the official modules, `vqvae.n_layers: 6` is the **attention head count** in the encoder/decoder, **not** depth. Depth is `enc_layers: 0`, `dec_layers: 1`. The **23** is the number of residual quantization **levels** (`manual_levels: [1, 4, 9, …, 484, 512]`), each with a 4096-entry codebook of dimension 384. Official paper Table 5 (OWT tokenizer) is the same idea at `L=1,024`, `K=32`, 111.2M params. NCM-GPT1 scales that hierarchy down to `L=512` / `K=23` and reports 92.28M.

Just the NCM-GPT1 codebooks are \(23 \times 4096 \times 384 = 36{,}700{,}160\) parameters. The surface token embedding is \(50{,}304 \times 384 = 19{,}316{,}736\) (counted in the README as part of the 19.52M embedding total with `wpe`). An iWSP agent cannot “hand-craft” tens of millions of embedding entries in an interpretable way. iWSP’s successful NLP models stay near **190k** parameters; algorithmic models compress to a few hundred.

The official NCM paper (Appendix C) trains tokenizers and generators **with AdamW, BF16, and tens of thousands of gradient updates** (e.g. OWT tokenizer 78,432 updates, generator 250,000; LM1B generator 100,000). That is the proven from-scratch path — and it is the path NCM-GPT1 is already on, on BookCorpus, separately from this study.

Both WSP papers’ limitations argue against expecting a 100M-parameter hierarchical generative model to be programmed from zero: iWSP calls deep hierarchy without backprop an open problem; Ok & Lee say written models recall stated facts and do not learn representations.

### D.2 What should be initialized randomly vs written by the agent

Pin the **NCM computation** (multiscale residual VQ-VAE + coarse-to-fine generator). Allow the agent to change **sizes** and to write tensors in closed form, as iWSP does, but reject replacements that delete the hierarchy (pure fact tables, external Python decoders, downloaded pretrained weights).

| Piece | Recommendation for an iWSP from-zero run |
| --- | --- |
| Pretokenizer (BPE or byte/char rules) | **Frozen encoding function**, not written by the agent. Gradient-family default: GPT-2 BPE + `<|pad|>`, `in_vocab_size=50304`, as in `config/gpt1.yaml`. Pilot exception: a compact char/byte pretok (see D.3) so embeddings are writable. |
| VQ-VAE `wte` / `wpe`, codebooks, residual convs, decoder block | **Written by the agent** in `write_weights`-style code, starting from a deterministic seed (iWSP default: `torch.manual_seed(0)` then overwrite). Random leftover weights should be treated as a failed / baseline iteration, not a trained model. |
| Generator transformer, level/pos encodings, tied codebook heads, level-0 unigram | **Written by the agent.** Level-0 in NCM-GPT1 is **not** predicted by the transformer (`predict_level0: false`); inference samples a **training unigram**. In iWSP that unigram must be a **closed-form** function of the visible training windows (e.g. a documented frequency table computed without backprop). Whether counting frequencies on the visible set is allowed should be audited the same way iWSP audits “weights depend on inputs only.” Prefer: compute the unigram inside the **fixed evaluator** from the frozen visible split, not inside agent code that could overfit hidden data. |
| Ridge / gradient / EMA codebook learning | **Forbidden** in the agent. Official VQ training uses codebook EMA (`decay: 0.99`) and a commitment loss — that is gradient/EMA training, not iWSP. Do not silently turn the evaluator into `train_tokenizer.py`. The brain-iWSP ridge precedent should **not** be stretched into “the evaluator may AdamW the VQ-VAE.” If a linear readout is ever used, it must be documented as a deviation and approved. |

### D.3 Recommended first experiment (pilot only — not run)

**Goal:** test whether an iWSP agent can improve a **tiny but real** NCM on packed MiniMind pretrain windows, with audits, at a size where writing weights is possible.

**Model name:** `NCM-MiniMind-iWSP-pilot`. New repo or directory; not `ncm-gpt1`.

**Two rungs:**

**Rung 0 — harness smoke (architecture already exists).** Use the existing `ncm-gpt1/config/smoke.yaml` sizes as a **template** (copy, do not edit the NCM-GPT1 repo): `L=16`, 4 VQ levels `[1,4,8,16]`, codebook 64, `embed_dim=32`, generator 2 layers × 32 dim × 4 heads, char pretok vocab 128. Measured **0.06M + 0.03M** params. Purpose: wire `write_weights` → NCM forward → metrics → CSV snapshot, on a handful of packed MiniMind lines or the smoke corpus. Quality will be bad; the pass criterion is “the loop runs and random init is a baseline.”

**Rung 1 — first meaningful language pilot.** A still-small NCM, **estimate, not instantiated this turn** (no `torch` in the study environment). Suggested starting config, to be counted on CPU before any agent run:

- Context `L=64` (or 128 if eval is still cheap). Still pack MiniMind paragraphs; do not pad one short paragraph per window.
- VQ levels `K=6`, e.g. `[1, 4, 8, 16, 32, 64]`.
- Codebook size 256, `embed_dim=64`, `enc_layers=0`, `dec_layers=1`, 4 decoder heads.
- Generator: **2 or 4** layers, `d_model=64` or `128`, 4 heads, `predict_level0=false`, block-diagonal attention as in official NCM.
- **Pretok (needs approval):** a compact byte or ASCII/CJK-char pretok with vocab a few hundred, **or** a small learned-free BPE far below 50k, so that `wte` is thousands of parameters, not 19M. This **deviates** from the prior “always keep GPT-2 pretok” gradient conclusion; it is proposed only so iWSP can actually write embeddings. Do **not** adopt MiniMind’s 6400-token **trained** vocab as a sneaky pretrained component (that would violate “no downloading pretrained weights” unless Nicholas explicitly allows a frozen MiniMind tokenizer as the pretok — still not a 6400-dimensional NCM copy of MiniMind-3).
- Keep Chinese text. Re-measure characters/token under the chosen pretok before freezing the config.

**Rough parameter estimate (labeled estimate):** with a 256-row pretok, `d=64`, `K=6`, codebook 256, and a 4×128 generator, total size is likely on the order of **10^5–10^6** parameters, not 10^8. That is already at or above iWSP NLP scale (~190k) but within a range where an agent can write **structured** circuits / small codebooks rather than millions of opaque floats. Instantiating the config with the official `count_params` helper is a required first implementation step.

**Data:** `pretrain_t2t_mini.jsonl` only; packed windows; document-level train/val split; cache. Start with a **cap** on windows (e.g. a few thousand to tens of thousands) so every iteration’s eval is seconds to minutes on one GPU or even CPU, in the spirit of iWSP’s 200-example visible set. Do not attempt to stream all 1.2 GB through the agent on every iteration.

**Agent loop** (adapted from `launch_claude.py` + `program.md`, new harness, NCM evaluator frozen):

1. **Propose.** Agent edits a local `write_weights(tokenizer, generator, task_data_handle)` and optional size hyperparameters. Unique `model_shorthand_name` + written description (what each codebook / head is supposed to do).
2. **Write.** Closed-form tensors only. Deterministic seed. Snapshot the file.
3. **Eval (fixed, non-editable)** on the **visible** packed windows only:
   - **Tokenizer:** token reconstruction accuracy (argmax decode vs gold pretok ids, ignore PAD) and reconstruction CE; VQ codebook usage / dead-code fraction as a diagnostic, not a license to run EMA.
   - **Generator:** per-level cross-entropy and exact-code accuracy at each level, with official `alpha=0` weighting (every code position equal; `ncm-gpt1/README.md` and paper §3.4 / Appendix A: this matches the ELBO term). Report a single scalar the agent can optimize, e.g. mean per-level CE or a length-weighted sum, plus the reconstruction-after-generate metric (encode gold → replace written levels → decode).
   - **Generation (cheap, qualitative):** a handful of fixed prompts, show coarse-to-fine decodes (`generate.py --show_levels` style). Not the primary score.
   - **Baselines logged once:** (i) random-init NCM (default `write_weights` no-op); (ii) tokenizer identity / copy-baseline if defined; (iii) level-0 unigram + random finer levels; (iv) “always PAD / always most-frequent token” CE.
4. **Audit** after the run (and spot-check during): no autograd / `optimizer.step` / `loss.backward` / `sklearn.fit` / weight downloads; `write_weights` rerun on **shuffled or replaced** visible text must not change weights that are supposed to be task-independent (or, if the unigram is allowed to depend on visible counts, that dependency must be confined to the evaluator). Final 200-word description → fresh session rebuild. Hidden packed val CE must be reported and must not have been visible to the agent.
5. **Iterate** for a fixed budget (e.g. 30 iterations, iWSP “easy” target), on CPU if possible, else one consumer GPU. Do **not** use the NCM-GPT1 Kaggle T4x2 quota unless Nicholas explicitly reallocates it.

**Success criteria for the pilot** (deliberately modest):

- The harness completes ≥30 audited iterations with no training violations.
- Best hidden tokenizer reconstruction and/or generator CE **beats random-init and unigram baselines** by a margin agreed in advance (suggestion: a clearly visible gap, not a 0.01 CE dip).
- A 200-word description is enough for a fresh agent to rebuild a model whose hidden CE is close to the original (iWSP NLP lost ~1.4 accuracy points; a CE analogue should be chosen after seeing baseline scale).
- The written description actually explains the weights (codebooks as lookup tables, attention as named circuits, etc.), not “a dump of 400k floats.”
- Failure is also a valid scientific outcome: it would support the papers’ claim that deep residual representations are not yet programmable without gradients.

**What “good” is not:** MiniMind-3 chat quality, official NCM TinyStories / OWT generative PPL (Table 1 of the NCM paper), or NCM-GPT1 Kaggle val CE (v7 had val CE 4.50 at step 28,000 and 4.30 at step 40,000 — a **gradient** run on BookCorpus, not a target for this pilot).

### D.4 A full-scale recipe, only if the pilot works

If, and only if, Rung 1 works and Nicholas approves scale-up:

1. Grow `L` toward 512, grow `K` toward the square schedule, grow width slowly. Re-count parameters at every rung.
2. Revisit GPT-2 pretok: it can remain the **frozen encode/decode function**, but the writable VQ `wte` is the scaling wall. Possible research directions (all open, none implemented here): factorized or hashed input embeddings; tying; writing **features** that a **small frozen** random projection maps into 384-d — these would be new method work, not a copy of the csinva harness.
3. Data: still pretrain-only; optionally move from `pretrain_t2t_mini.jsonl` to `pretrain_t2t.jsonl`.
4. Official-style generative PPL under a frozen reference LM can be added as a **hidden** metric (official NCM `evaluate.py` / `eval_shard.py` for TinyStories, OWT, LM1B). It is too expensive and too uninterpretable to be the agent’s only visible score early on.

A 12L/768/23-level model should be treated as a **gradient** problem (the NCM paper’s method), not as something iWSP is currently known to be able to write.

### D.5 What cannot be copied from the csinva repo

- The `SimpleTransformer` class and character-level `Task` API (no VQ encode/decode, no level hierarchy, no pack-to-`L` corpus).
- Exact-match accuracy of a short answer string as the only metric.
- The assumption that 200 examples and a CPU process are always enough (true for 3×64 nets; a 100M NCM forward over many 512-windows is a different cost model).
- Permission for the agent to freely replace the architecture with a non-transformer (in iWSP evolve, a transformer is required: “The model must generate the answer autoregressively using a transformer architecture”). For NCM, an analogous sentence must require the VQ hierarchy + coarse-to-fine generator, or the agent will follow Ok & Lee and write a table.
- Brain-encoding ridge as a template for “the evaluator may train the hard part.”
- Prompts that mention addition circuits, Gabor filters, or fMRI — they have to be rewritten around residual codes, reconstruction, and per-level CE.
- Run folders / Claude launch scripts can be **adapted** (restricted tools, CSV log, snapshots, audits, 200-word rebuild). They cannot be pointed at NCM-GPT1 and “just run.”

### D.6 Compute realism

- **Kaggle T4×2 (~30 GPU-hours/week, 12-hour session cap)** is already the NCM-GPT1 **gradient** resume path (BookCorpus, `config/kaggle.yaml`, v7 stopped at step 40,457 / 100,000). This study must not submit jobs or propose reallocating that quota by default. A full NCM-GPT1-scale iWSP search would also be a poor use of those hours: eval of a 100M model is possible on T4, but **writing** 194M weights is the blocker, not the GPU.
- **iWSP published searches** were API-cost heavy and (for transformers) CPU-eval cheap. A 30-iteration Opus pilot at similar session style might be on the order of the per-run share of $449 / 34 ≈ **$13 list** if eval stays tiny — **this is a rough extrapolation, not a quote**. A hidden-set rebuild audit adds more. If each iteration dumps megabytes of weight literals into the prompt/file, token cost will climb fast; the agent should write **code that generates tensors** (loops, closed-form patterns, small lookup tables), not paste 10^6 floats.
- **Local / box:** this study environment is CPU-only and did not have `torch` installed. A Rung 0 smoke loop can be CPU. Rung 1 may want one GPU if `L=64` batches are slow, but it should be designed to fail cheaply.
- Official NCM training budgets (paper Appendix C, for contrast, **gradient**): TinyStories generator 50,000 updates at global batch 2,048; OWT 250,000 × 256 × 1,024 tokens. Those budgets are irrelevant to iWSP except as a reminder of what gradient training considers “from scratch.”

---

## (E) What not to do

1. **Do not start training, submit Kaggle jobs, open or merge PRs, or write into `nicholashui/ncm-gpt1`.** This includes not “just adding an iWSP script” to that repo without a new, explicit request.
2. **Do not resume or replace the NCM-GPT1 BookCorpus gradient run** with iWSP, MiniMind data, or a different pretok. NCM-GPT1 stays 12L/768/12-head, context 512, 23-level VQ-VAE, GPT-2 pretok, `lucadiliello/bookcorpusopen`.
3. **Do not assume the csinva repo can train an LM from scratch**, or that iWSP and Ok & Lee are one codebase.
4. **Do not let the agent collapse to gradient training** (`backward`, Adam, official `train_tokenizer.py` / `train_generator.py`, codebook EMA, scikit-learn / logistic fits on the visible set). Audit as iWSP does. If someone wants a gradient MiniMind NCM, that is a different project (and was already studied separately).
5. **Do not accept uninterpretable weight dumps** (numpy files of random-looking tensors, generated by a silent inner optimizer, or “I sampled 50k embeddings from N(0,1)”). The 200-word rebuild test exists to catch this.
6. **Do not pad each short MiniMind paragraph to 512** (or to pilot `L`). Pack windows. Prefer sentence boundaries when documents are long.
7. **Do not mix SFT / DPO / RLAIF / tool-dialogue into pretraining.**
8. **Do not quietly adopt MiniMind-3’s 6400 vocab, 8×768 chat model, or 768-token training length** and call it NCM.
9. **Do not ignore Chinese tokenization inefficiency** under GPT-2, and do not claim a 512-token context is “the same length” in Chinese and English.
10. **Do not treat official NCM generative PPL or MiniMind-3 chat as the pilot’s pass bar.**
11. **Do not spend NCM-GPT1’s weekly T4 quota on an iWSP search without a new approval.**
12. **Do not skip a license check** on `jingyaogong/minimind_dataset` (Apache-2.0 + CC-BY-NC-2.0 on the card).

---

## (F) Open questions and approvals needed

These are decisions for Nicholas Hui; this study does not assume answers.

1. **Permission to run anything at all** — Rung 0 harness smoke, Rung 1 agent loop, data download, API spend. None of that is approved by this document.
2. **Model name** — recommend `NCM-MiniMind-iWSP` / `NCM-MiniMind-iWSP-pilot`. Confirm.
3. **Pretokenizer exception** — may the pilot use a compact char/byte pretok so embeddings are writable, or must it keep GPT-2 BPE (and then how should a 50,304-row `wte` be written interpretably)? This is the main design conflict between the earlier gradient MiniMind study and iWSP’s write-in-code constraint.
4. **Visible-set rules for the level-0 unigram and any count-based tables** — evaluator-owned statistics on a frozen visible split, or forbidden entirely?
5. **Iteration budget, agent model, and API budget** — e.g. 30 iterations of Opus vs a cheaper model; list-price reference points are in Table A7.
6. **Where to compute** — CPU, a local GPU, or a **new** cloud budget. Default: **not** the NCM-GPT1 Kaggle T4×2 session.
7. **Validation split and window cap** on `pretrain_t2t_mini.jsonl`.
8. **License review** of the MiniMind dataset for the intended use (private research vs public weights).
9. **If the pilot fails** (likely, given both papers’ limitations), is that an acceptable published-style negative result, or is the fallback a **gradient** from-scratch NCM-MiniMind (separate from NCM-GPT1)? That fallback must still not overwrite the BookCorpus run.
10. **Architecture pin** — confirm that table-only WSP solutions are out of scope even if they score better, because the scientific question is iWSP **of an NCM**, not “any writable model on MiniMind text.”

### F.1 Measurements this study did not (re)do

- Characters/token of MiniMind Chinese/English under GPT-2 or a compact pretok (prior estimate and MiniMind’s own 1.5–1.7 chars/token claim only).
- Instantiation of the proposed `L=64` config to replace the parameter **estimate** with a `count_params` measurement (no `torch` here).
- Download or length-histogram of `pretrain_t2t_mini.jsonl`.
- Any agent iteration, GPU job, or training step.

---

## Source index (opened this turn)

- Papers: arXiv PDFs `2611.18114`, `2611.22055`, `2610.14162v1`, extracted to `/workspace/iwsp-ncm-study-src/papers/`.
- `csinva/weight-space-programming-autoresearch`: `README.md`, `CLAUDE.md`, `citation.bib`, `pyproject.toml`, `experiments/README.md`, `experiments/evolve/program.md`, `interpretable_transformer.py`, `src/task.py`, `src/eval.py`, `launch_claude.py`, `experiments/runs/*/heldout_trec.json`, `analyze/toy_examples/report.html`.
- `effl-lab/Weight-Space-Programming`: `README.md` (and paper §2, §7–8).
- `jingyaogong/minimind`: `README_en.md` §§Ⅱ–Ⅴ, dataset notes, license; `dataset/dataset.md`.
- Hugging Face API + raw `README.md` for `jingyaogong/minimind_dataset`.
- `HazyResearch/ncm`: `README.md`, `models/vqvae.py`, `config/eval/tinystories.yaml`, paper Appendix B–C.
- Local `/workspace/ncm-gpt1` (read-only): `README.md`, `config/gpt1.yaml`, `config/kaggle.yaml`, `config/smoke.yaml`, `utils/data.py`:`pack_documents`.

