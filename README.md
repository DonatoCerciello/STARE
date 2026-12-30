# STARE: when does event text help sensor forecasting?

## 📝 Abstract

Ambient intelligence IoT systems increasingly receive textual event reports alongside their sensor streams, but it is often unclear whether these reports actually improve forecasts. This paper addresses the question with a control protocol that tests, one property at a time, what in the text produces a gain: its timing, its presence, the identity of the report or its meaning, with decision rules fixed in advance. The protocol uses STARE, a text head added to a numerical forecaster. STARE groups reports into topics from their embeddings, asks an LLM whether each report pushes the target up or down, and adds one correction per topic. Without reports it returns the original forecast, every correction can be traced to a topic, and it costs only 1.6 $\mu s$ per forecasting window. Experiments cover semi-synthetic news, energy and public health reports, and $200$ freeway sensors with incident reports. The benefit of text depends on how early it anticipates the target. News announcing an event reduces the mean squared error by up to 32.7$\%$; mostly retrospective energy reports reduce it by 4.2$\%$; incident reports, issued after the slowdown begins, reduce it by less than 0.5$\%$, and only on large errors. These gains depend on both timing and LLM guidance: text from the wrong period eliminates most or all of them, while the direction provided by the LLM becomes essential when reports disagree. Grouping reports into topics adds a further benefit, but only when useless reports differ in style from useful ones, whereas on traffic reports the forecaster relies on the template rather than on its meaning. Because what drives the gain changes from one dataset to another, such controls should be run before trusting the text in an IoT deployment.

![STARE architecture](figures/framework.png)

**STARE** (Signed-Topic Additive Residual for Events) adds a text correction p(o) to a fixed numerical forecaster b(o):

- **stage 1** trains the text-free forecaster E, b(o) = (1 − ω) DLinear(x_o) + ω π(o) (+ β on traffic), on the
  series alone;
- **stage 2** keeps E frozen and trains only the text head. Each distinct text is embedded once by a frozen
  `bert-base-uncased` and signed once by an LLM (direction up / down / none); facts are grouped into K = 32 soft
  topics learned by a neighbour-consistency loss, and p(o) = Σ_k S_k(o) a_k with S_k(o) = Σ_f q_fk s_f.

Without admissible facts the head returns exactly zero, so every difference from E is caused by the text, and the
correction decomposes exactly by topic. At inference the memberships are a cached table: a window costs
F_max·K + K·H multiply–adds.

The **control protocol** replaces one property of the text at a time: text from the wrong period (calendar placebo),
a single topic (One-topic), topics fixed by position, event or text identity, permuted memberships, paraphrased
reports, a neighbour-aware stage 1 (E-nb), and dropped, sign-flipped or delayed facts at test time.

## Repository

```
stare/            the package
  text.py          BERT embeddings, LLM prompts and parsing
  model.py         stage 1 (DLinear + prior, E-nb), STARE and the topic controls, Attention+features, MM-TSFlib fusion
  weekly.py        Time-MMD Energy / Public Health: report parsing, admissible facts, causal prior, splits,
                   semi-synthetic overlays
  xtraffic.py      XTraffic District 4: incident-sensor facts, canonical sentences, splits, neighbours, paraphrases
  train.py         two-stage training and prediction
scripts/
  prepare_timemmd.py     Time-MMD CSVs -> work/timemmd
  prepare_xtraffic.py    XTraffic release -> work/xtraffic_<year> (+ BERT embeddings)
  make_semisynthetic.py  the semi-synthetic benchmark (event sampling, LLM news and distractors) -> work/semisynthetic
  sign_texts.py          LLM signs of the facts (weekly data) and of the CHP event types (XTraffic) -> work/llm_signs
  make_paraphrases.py    eight LLM paraphrases of every canonical XTraffic sentence -> work/xtraffic_paraphrases
  run.py                 train and evaluate one configuration
  select_config.py       validation selection of w, gamma and persistence
  evaluate.py            rel, relMAE and paired differences with bootstrap intervals
```

## ⚙️ Setup

```bash
pip install -r requirements.txt
```

A GPU is recommended for BERT and for the XTraffic runs. The LLM calls go to an OpenAI-compatible server on
`127.0.0.1:8091`, e.g. llama.cpp: `llama-server -m Qwen3.8-27B-Q8_0.gguf -ngl 99 -c 4096 --port 8091`
(Qwen2.5-7B-Instruct for the XTraffic event types).

## 🗂️ Data and Resources
The data used in this study are [**Time-MMD**](https://neurips.cc/virtual/2024/poster/97582) and [**XTraffic**](https://arxiv.org/html/2407.11477v1).

```bash
python scripts/prepare_timemmd.py --raw /path/to/Time-MMD/data
python scripts/prepare_xtraffic.py --raw /path/to/xtraffic --year 2023      # and --year 2024
python scripts/make_semisynthetic.py events          # then: news, distractors (LLM)
python scripts/sign_texts.py weekly Energy           # and Public_Health (LLM)
python scripts/sign_texts.py xtraffic 2023           # LLM; then: xtraffic 2024 (reuses the 2023 labels)
python scripts/make_paraphrases.py generate          # LLM, only for the paraphrase control; then: embed
```

The semi-synthetic variants are built on the fly from Time-MMD and `work/semisynthetic`; their names are
`<base>@<rate><amplitude>d<rho>`: base `Energy` or `Public_Health`, event rate `r26` (1/26) or `r6` (1/6), shift
`a10` (1 sd of 12-step differences) or `a40` (4 sd), `rho` = 0, 1 or 3 distractors per news item
(e.g. `Energy@r26a10d3`).

## 🚀 Running the models

```bash
# XTraffic (selected configuration: w = 0.3, gamma = 0, persistence 15 min = 3 steps; seeds 2021-2023)
python scripts/run.py --dataset xtraffic --year 2023 --head stare --seed 2021
python scripts/run.py --dataset xtraffic --year 2023 --head stare --arm calendar --seed 2021   # calendar placebo
python scripts/run.py --dataset xtraffic --year 2023 --head one --seed 2021                   # One-topic
python scripts/run.py --dataset xtraffic --year 2023 --head position --seed 2021              # Position-2
python scripts/run.py --dataset xtraffic --year 2023 --head permuted --seed 2021              # Permuted topics
python scripts/run.py --dataset xtraffic --year 2023 --head identity --seed 2021              # Identity topics
python scripts/run.py --dataset xtraffic --year 2023 --head event_position --seed 2021        # Event x position
python scripts/run.py --dataset xtraffic --year 2023 --head event --seed 2021                 # Event-only
python scripts/run.py --dataset xtraffic --year 2023 --head stare --paraphrase --seed 2021     # paraphrased text
python scripts/run.py --dataset xtraffic --year 2023 --head stare --neighbours --seed 2021     # STARE on E-nb
python scripts/run.py --dataset xtraffic --year 2023 --head attention --persistence 12 --seed 2021
python scripts/run.py --dataset xtraffic --year 2023 --head mmtsflib --persistence 12 --seed 2021

# Time-MMD and semi-synthetic (H = 12)
python scripts/run.py --dataset Energy --head stare --gamma 0.001 --w 0.01 --seed 2021
python scripts/run.py --dataset Public_Health --head stare --gamma 0 --w 0.3 --seed 2021
python scripts/run.py --dataset Energy@r26a10d3 --head stare --gamma 0.003 --w 0.1 --seed 2024

python scripts/evaluate.py --runs runs
```

**Heads**: `E` (stage 1 only), `stare`, `permuted`, `one`, `position`, `identity`, `event_position`, `event`,
`attention`, `mmtsflib`. 

**Stage 1** is trained once per dataset, w and seed and cached in `runs/stage1` (on the semi-synthetic data it does not
depend on rho).

**Hyperparameters** are selected on the validation MSE averaged over three seeds (`scripts/select_config.py`): stage-1 prior
weight ω ∈ {0.01, 0.1, 0.3}; group-lasso strength γ ∈ {0, 0.003, 0.03};
on XTraffic the persistence Δ ∈ {15, 30, 60} min.

## 💎 Acknowledgment

This work was supported by the MSCA Doctoral Networks project T.U.A.I. - Towards an Understanding of Artificial Intelligence via a transparent, open and explainable perspective (TUAI) project, N°101168344.
