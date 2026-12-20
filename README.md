[![KWIP · Hydra v2 · Token routing](docs/hydra.png)](https://kwip.info/work/hydra/)

# Hydra Research

**A router gives the recurrent path 47% of the weight on its second step. What happens if you switch that path off?**

In this run, every winning digit stays the same. Switch off attention instead and 87% of the predictions change. This small PyTorch experiment makes the distinction visible. You can inspect what a router assigns to each path, then intervene to see which decisions actually depend on it.

[Open in Colab](https://colab.research.google.com/github/kwip-info/hydra-research/blob/main/Hydra.ipynb) · [Read the notebook](Hydra.ipynb) · [Hydra v2](https://kwip.info/work/hydra/) · [Trevor Ewert on LinkedIn](https://www.linkedin.com/in/trevor-ewert/)

## Run the experiment

In Colab, choose a CPU runtime and run all cells. Each run starts from random weights and generates its own data. The notebook includes the model and experiment code. No Drive mount, external corpus, pretrained weights or tokenizer files are required.

For a local run, use Python 3.11–3.13 and a PyTorch build for your platform.

```bash
git clone https://github.com/kwip-info/hydra-research.git
cd hydra-research
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py
python -m unittest -v
```

### The task

Given `2 0 1 3 0 0 0 5 | `, predict `2 0 1 3 0 0 0 5`. The separator has ID 8. The eight digits are independent uniform samples from 0 through 7. Each prediction sees the prompt and the **correct** preceding replay digits. This is teacher-forced token accuracy. A correct early guess cannot rescue a later mistake.

[Training](experiment.py) uses 200 AdamW updates, batches of 32, a learning rate of 0.003 and seed 42. We exclude all 256 evaluation prompts from training. Each comparison uses the same trained weights, prompts and 2,048 scored positions.

## What changes when one component is disabled?

| Intervention | Correct digits | Winners changed | Mean logit cosine |
| --- | ---: | ---: | ---: |
| Full model | 100.00% | 0.00% | 1.00000 |
| Remove causal attention | 12.60% | 87.40% | 0.05264 |
| Remove gated feed-forward path | 100.00% | 0.00% | 0.98465 |
| Remove recurrent state | 100.00% | 0.00% | 0.95936 |
| Force equal routing weights | 69.63% | 30.37% | 0.61514 |
| Bypass cross-factor mixing | 100.00% | 0.00% | 0.99943 |

The reference numbers matched on Apple Silicon CPU with Python 3.13 and PyTorch 2.8.0 and 2.16.0. Exact values can vary. Try `python experiment.py --seed 7`. In that run removing attention left 13.09% accuracy and equal routing left 80.08%. Changing the seed changes both the training run and the evaluation prompts.

**Read the columns together.** We compare each nine-dimensional score vector with its full-model counterpart, then average their cosine similarities. The changed-winner column counts different top predictions. Removing a path zeros its contribution at every step without redistributing the weight. This can also change the scale of a residual update. These are inference-time interventions. A smaller architecture trained from scratch could behave differently.

## Inside 17,611 parameters

The [model](model.py) splits each 48-channel token into two 24-channel groups called factors. Each of three steps has its own router. It looks at the whole token and produces a three-way softmax for each factor. All three operations run at every step and share parameters across steps and factors.

| Path | Information available |
| --- | --- |
| Causal attention | Earlier tokens and the current token |
| Gated feed-forward network | The current position |
| Recurrent state | A learned running summary up to the current position |

A gated attention layer mixes the two factors at a single position before the residual update. Each router starts with equal weights. In the reference run, the mean attention weight over scored positions and factors starts at 0.911 in step one. In step two the state path gets 0.472. The notebook lets you inspect a single token alongside these means.

### Checking the recurrence

The state update is `s[t] = g[t] * s[t-1] + v[t]`, with a learned gain and gated update. To apply two updates in order, compose their gains as `g2 * g1` and their offsets as `v2 + g2 * v1`. The parallel scan doubles its stride until every position includes its full prefix.

[Tests](test_model.py) compare outputs and gradients with a sequential loop, verify state carry across a split, perturb future tokens, check router gradients and confirm that a short training run replays. The training experiment resets state at each window. Only the scan helper accepts an initial state.

## Scope and provenance

I adapted the three-path architecture from my [Hydra in Colab](https://kwip.info/work/hydra-colab/) work. This compact experiment isolates the routing question on a synthetic task. The historical 97.7M-parameter Apple Silicon run and 498M-parameter T4 run used other sizes, data and training settings. The numbers above apply only to this copy task.

To change the experiment, edit the Python sources and run `python walkthrough.py` to regenerate the notebook. The tests check that both stay in sync.

Related experiments · [Expert Routing](https://github.com/kwip-info/expert-routing) explores gradient flow through a sparse choice. [Tiny Reader](https://github.com/kwip-info/tiny-reader) tests word order with paired examples.

Copyright © 2026 KWIP LLC. Released under the [MIT license](LICENSE).
