# TMLogit · Transformer Mixed Logit

TMLogit uses one transformer design for six choice models. Each model reads a shopper's history once to predict choices across eight trips.

## System architecture

![The transformer converts 128 events and two queries into fixed tastes or a taste distribution. The choice model combines tastes with prices and attributes to predict choices.](results/architecture.png)

[Logit](logit.py) · [Nested logit](nested_logit.py) · [Cross-nested logit](cross_nested_logit.py) · [Correlated normal](normal.py) · [Latent class](latent_class.py) · [Normal mixture](mixture.py)

## Recovery

We simulate choices from a mixture of two normals and fit the same model. Each dot represents one shoe in a held-out menu. The dashed line marks exact recovery.

![True and estimated expected utility for the normal mixture, with errors for price, both attributes and their sum.](results/recovery.png)

## Same menu, different histories

Two simulated shoppers see the same four shoes at equal prices. Their [histories](results/histories.png) have the same counts in every category and the same last 32 events. Only two earlier pairs of values switch places.

### Attention weights

Orange marks the events the simulator uses to set the mixture weights. The [fitted mixture](results/README.md#attention-check) gives both shoppers the same attention weights because their category sequences match.

![The two heads put the most weight on events 80 and 55. The right column shows how often the target ranks first across all held-out histories.](results/attention.png)

### First choice

The values at those events change the predicted mixture weights. A and B are brands. Each offers a running shoe (1) and a walking shoe (2). **Bold** marks the most likely choice.

| Shopper | Values at 80, 55 | Mixture weights | A1 | A2 | B1 | B2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0, 0 | 75.4% / 24.6% | **57.9%** | 14.4% | 7.8% | 19.8% |
| 2 | 1, 1 | 19.9% / 80.1% | 15.7% | 7.8% | 16.1% | **60.5%** |

[Removing the learned recency bias](results/README.md#attention-check) makes the two shoppers' choice probabilities match to six decimal places.

## Replication

```bash
git clone https://github.com/rawatpranjal/TMLogit.git
cd TMLogit
uv venv --python 3.11.14
source .venv/bin/activate
uv pip install -r requirements.txt
python replicate.py
```

Run [`python shoppers.py --weights`](shoppers.py) for the saved example or [`python tables.py`](tables.py) to check the published tables.

[Study and comparisons](study.md) · [Results and checks](results/README.md) · [References](study.md#connections-to-the-literature) · [MIT license](LICENSE)
