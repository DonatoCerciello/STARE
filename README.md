# STARE: when does event text help sensor forecasting?

## 📝 Abstract

Textual event reports are increasingly available alongside sensor streams in ambient intelligence IoT systems, yet it remains unclear when their content genuinely improves forecasting. This paper proposes a control protocol that separates the contributions of report timing, presence, identity and semantic content with preregistered decision rules. As its instrument, the STARE head has been introduced, which augments a fixed numerical forecaster with topic-wise corrections derived from text embeddings and LLM directions, falls back exactly to the text-free forecast, decomposes each correction by topic and adds only 1.6 $\mu s$ per forecasting window. Experiments on semi-synthetic news, energy and public-health reports and $200$ freeway sensors with incident reports show that the value of text depends on how directly it anticipates the target: the mean squared error falls by up to 32.7 $\%$ after news announcing an event, by 4.2 $\%$ overall with mostly retrospective energy reports, and by less than 0.5 $\%$, only on large errors, with incident reports issued after the slowdown begins. Text from the wrong period removes most or all of the gain, and wherever reports point in different directions the LLM direction is essential. Grouping reports into topics helps only when the representation separates informative from uninformative text: learned topics outperform an unclustered sum when the two differ in genre, whereas on templated traffic reports the identity of the template matters more than its meaning. These findings suggest validating the textual channel of an IoT deployment with such controls before trusting it.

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