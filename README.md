# TMLogit · Transformer Mixed Logit

TMLogit compares six models of repeated choice. Each model uses a transformer to estimate tastes from an individual's history.

## System architecture

![The transformer converts 128 events and two queries into fixed tastes or a taste distribution. The choice model combines tastes with prices and attributes to predict choices.](results/architecture.png)

[Logit](logit.py) · [Nested logit](nested_logit.py) · [Cross-nested logit](cross_nested_logit.py) · [Correlated normal](normal.py) · [Latent class](latent_class.py) · [Normal mixture](mixture.py)

## Recovery

Normal mixture · One point per held-out option · Dashed line for exact recovery

![True and estimated expected utility for the normal mixture, with errors for price, both attributes and their sum.](results/recovery.png)

## Same menu, different histories

![Two histories with identical category counts and final 32 events. Only the values at events 8, 41, 55 and 80 differ.](results/histories.png)

### Attention weights

![Both shoppers share the same attention weights. Orange marks the two target events. The right column shows how often each target ranks first in the holdout sample.](results/attention.png)

### First choice at equal prices · Normal mixture

| Shopper | Values at 80, 55 | Mixture weights | A1 | A2 | B1 | B2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0, 0 | 75.4% / 24.6% | **57.9%** | 14.4% | 7.8% | 19.8% |
| 2 | 1, 1 | 19.9% / 80.1% | 15.7% | 7.8% | 16.1% | **60.5%** |

[Menu and event swaps](results/README.md#two-shoppers) · [Recency check](results/README.md#attention-check) · [All three mixed models](study.md#same-menu-different-histories)

## Replication

```bash
git clone https://github.com/rawatpranjal/TMLogit.git
cd TMLogit
uv venv --python 3.11.14
source .venv/bin/activate
uv pip install -r requirements.txt
python replicate.py
```

Weights [`python shoppers.py --weights`](shoppers.py) · Table checks [`python tables.py`](tables.py)

[Study and comparisons](study.md) · [Results and checks](results/README.md) · [References](study.md#connections-to-the-literature) · [MIT license](LICENSE)
