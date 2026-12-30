# TMLogit · Transformer Mixed Logit

TMLogit uses a shopper's history to predict repeated choices. Six models share one transformer architecture. They differ in how products compete and how much tastes can vary among shoppers with the same history.

[Choice problem](#the-choice-problem) · [Models](#model-and-notation) · [Recovery](#parameter-recovery) · [Comparisons](#model-comparisons) · [Two shoppers](#same-menu-different-histories) · [Replication](#reproduce-the-results)

## The choice problem

On each of eight shopping trips, a shopper chooses among four pairs of shoes. Two brands (A and B) each offer a running shoe (1) and a walking shoe (2). If the price of A1 rises, the shopper can switch to the same brand (A2), the same style (B1) or neither (B2).

The shopper chooses the option with the highest utility. Price and two product attributes determine systematic utility $V$. Adding a random term gives total utility $U$.

### From utility to choice probabilities

Each person $i=1,\ldots,N$ chooses among four options $j=1,\ldots,4$ on occasions $t=1,\ldots,8$. Each option has a centered price $p_{itj}$ and two attributes $x_{itj,1},x_{itj,2}$. All people share the price slope $\gamma$. The two attribute slopes form the taste vector $\beta_i=(\beta_{i1},\beta_{i2})^\top$. The slopes can differ across people but stay fixed for all eight choices.

$$
\begin{aligned}
V_{itj}(\beta_i) &=
\underbrace{\gamma p_{itj}} _ {\text{price}}
+\underbrace{\beta_{i1}x_{itj,1}} _ {\text{attribute 1}}
+\underbrace{\beta_{i2}x_{itj,2}} _ {\text{attribute 2}},\\
U_{itj} &= V_{itj}(\beta_i)+\varepsilon_{itj}.
\end{aligned}
$$

For a given taste vector, independent standard Gumbel errors $\varepsilon_{itj}$ give the conditional logit probability

$$
P_{itj}(\beta)=
\frac{\exp V_{itj}(\beta)}{\sum_{m=1}^4 \exp V_{itm}(\beta)}.
$$

In ordinary logit, raising the price of A1 leaves the odds of choosing A2 over B1 unchanged. Nested models let those odds change when products share a brand or style. Mixed models allow shoppers with the same history to have different tastes.

## Model and notation

The transformer reads 128 events that occur before the first choice. In the first three models it predicts the two slopes directly. In the mixed models it predicts a distribution over slopes. The simulator draws one pair from that distribution for each person.

| Model | Predicted from history | Shared across people | Run recovery |
| --- | --- | --- | --- |
| Logit | Two slopes | No nest parameters | [`python logit.py`](logit.py) |
| Nested logit | Two slopes | Brand nest dissimilarity | [`python nested_logit.py`](nested_logit.py) |
| Cross-nested logit | Two slopes | Dissimilarity and brand allocation | [`python cross_nested_logit.py`](cross_nested_logit.py) |
| Correlated normal | Means and standard deviations | One correlation | [`python normal.py`](normal.py) |
| Two latent classes | Class probabilities | One slope pair per class | [`python latent_class.py`](latent_class.py) |
| Two normal components | Component probabilities, means and standard deviations | Zero correlation within each component | [`python mixture.py`](mixture.py) |

### From history to tastes

The [transformer](transformer.py) receives the event history $H_i$ and two category queries $q_i$. Event $s$ has category $c_{is}$, binary value $v_{is}$ and rank $r_{is}$, the number of later events in that category. Each head $d\in\lbrace 1,2\rbrace$ reads one query.

$$
\begin{aligned}
u_{ids}
&=\underbrace{\frac{Q_d(q_{id})^\top K_d(c_{is})}{\sqrt{24}}} _ {\text{category match}}
+\underbrace{B_d(r_{is})} _ {\text{recency within category}},\\
a_{id}&=\sum_{s=1}^{128}
\frac{\exp u_{ids}}{\sum_{\ell=1}^{128}\exp u_{id\ell}}E_d(v_{is}),\\
h_i&=a_i+f(a_i).
\end{aligned}
$$

$Q_d$ and $K_d$ return learned vectors of length 24. $B_d$ and $E_d$ return scalars. The residual network $f$ combines the two heads. A linear layer $W h_i+b$ gives the history-dependent parameters.

> [!NOTE]
> The encoder runs once per person in each forward pass. All menus, options and integration points reuse $h_i$.

### Logit, nested logit and cross-nested logit

In these three models, the transformer predicts $\beta_i=W h_i+b$ directly. Fix one person and occasion and write $V_j=V_{itj}(\beta_i)$. Nested logit groups products by brand $B(j)$. Cross-nested logit also groups them by style $S(j)$. These groups are called nests. The labels enter the choice rule only.

For a pair $m$ that contains $j$, define its contribution to the numerator using the shared dissimilarity $\lambda\in(0,1)$.

$$
R_{jm} = \exp(V_j/\lambda)
\left(\sum_{k\in m}\exp(V_k/\lambda)\right)^{\lambda-1}.
$$

$$
P_j=\frac{A_j}{\sum_{k=1}^{4}A_k},
\qquad A_j=
\begin{cases}
\exp V_j & \text{logit},\\
R_{j,B(j)} & \text{nested logit},\\
\alpha R_{j,B(j)}+(1-\alpha)R_{j,S(j)} & \text{cross-nested logit}.
\end{cases}
$$

Each nested model estimates its own $\lambda$. Cross-nested logit also estimates the brand weight $\alpha\in(0,1)$. These parameters use sigmoid transforms. The [likelihood](logit.py) sums the log probabilities of the eight observed choices for each person. The [independent calculation](nest_simulation.py) sums over nests using the probability of the nest times the conditional probability of the product.

> [!NOTE]
> The allocation $\alpha$ determines nest membership. The price experiment measures how demand changes. At $\lambda=1$ both nested models reduce to logit and the choice probabilities no longer depend on $\alpha$.

### Three mixed logit distributions

The three mixed models use the ordinary logit probability conditional on tastes. They differ in the distribution of the taste vector.

Let $C_i$ select one of $K$ components with $\Pr(C_i=k\mid h_i)=\pi_{ik}$ and let $z_i\sim\mathcal N(0,I_2)$ be independent of the component and history. Each $D$ is a diagonal matrix of standard deviations. A raw scale $\xi$ gives a standard deviation $\log(1+\exp\xi)$. For two components, the log odds $\eta_i$ give $\pi_i=\mathrm{softmax}(0,\eta_i)$.

$$
\beta_i =
\begin{cases}
\mu_i+D_i L z_i & \text{correlated normal},\\
m_{C_i} & \text{two latent classes},\\
\mu_{iC_i}+D_{iC_i}z_i & \text{two normal components}.
\end{cases}
$$

- **[Correlated normal](normal.py)** learns $\mu_i,D_i$ from history. A shared scalar $c$ sets $\rho=c/\sqrt{1+c^2}$ and the factor $L$ below.
- **[Latent classes](latent_class.py)** learn $\pi_i$ from history and share the two taste vectors $m_1,m_2$ across people.
- **[Normal mixture](mixture.py)** learns $\pi_i,\mu_{ik},D_{ik}$ from history. The slopes are independent within each component given history.

$$
L=\begin{pmatrix}
1 & 0\\
\rho & \sqrt{1-\rho^2}
\end{pmatrix},
\qquad
\mathrm{Var}(\beta_i\mid h_i)=D_iLL^\top D_i
\quad\text{(correlated normal).}
$$

### Mixed logit panel likelihood

One person's eight choices form a panel. Let $y_{it}$ denote the observed choice on occasion $t$. For component $k$, transform fixed quadrature node $z_r$ into $\beta_{ikr}$ using the relevant distribution above. With normalized node weights $w_r$, the [optimizer](estimation.py) minimizes

$$
-\frac{1}{8N}\sum_{i=1}^{N}\log\left(
\sum_{k=1}^{K}\pi_{ik}\sum_{r=1}^{R} w_r
\underbrace{\prod_{t=1}^{8}P_{it,y_{it}}(\beta_{ikr})} _ {\text{one taste vector for all eight choices}}
\right).
$$

> [!IMPORTANT]
> The [panel likelihood](likelihood.py) averages the **product** of choice probabilities over tastes. Averaging each choice separately would give the person a new taste draw on every occasion.

The correlated normal has $K=1$ and $\pi_{i1}=1$. Both mixtures have $K=2$. Each latent class uses one point of weight one. Continuous slopes use $R=Q^2$ Gauss–Hermite points per component for $Q$ nodes per dimension. Fixed nodes and exact summation over classes let [gradients](checks.py) pass through the distribution parameters to the encoder.

### Conditional moments for mixed logit

To compare tastes across the three distributions, we compute their means and covariances given history. Let $m_{ik}$ and $S_{ik}$ denote the mean and covariance in component $k$. The [conditional moments](evaluation.py) are

$$
\begin{aligned}
\bar\beta_i &= \sum_{k=1}^{K}\pi_{ik}m_{ik},\\
\Sigma_i &= \underbrace{\sum_k \pi_{ik} S_{ik}} _ {\text{within components}}
+\underbrace{\sum_k \pi_{ik}(m_{ik}-\bar\beta_i)(m_{ik}-\bar\beta_i)^\top} _ {\text{between components}}.
\end{aligned}
$$

The [moments grid](results/moments.png) plots $\bar\beta_i$ and the diagonal of $\Sigma_i$. The [expected utility grid](results/utility.png) uses [each term](utility.py) of $V_{itj}(\bar\beta_i)$. For latent classes, $S_{ik}=0$, so all variation comes from differences between class centers.

## Parameter recovery

We simulate choices from each model, fit that same model and compare its estimates with the known values for new shoppers. Each study uses one seed. In every plot, the horizontal axis shows the true value, the vertical axis shows the estimate and the dashed line marks equality.

### Logit and the two nested models

The true price slope is −1.10. Where applicable, the true dissimilarity λ is 0.45 and the brand allocation α is 0.65. The first three numeric columns give estimates. From β₁ onward, entries are root mean squared errors (RMSEs) for the slopes and the terms in utility.

| Model | Price slope | λ | α | β₁ | β₂ | Price term | Attribute 1 | Attribute 2 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logit | -1.0989 | n/a | n/a | 0.0267 | 0.0259 | 0.0010 | 0.0232 | 0.0224 | 0.0322 |
| Nested logit | -1.1035 | 0.4560 | n/a | 0.0184 | 0.0226 | 0.0030 | 0.0160 | 0.0196 | 0.0254 |
| Cross-nested logit | -1.1010 | 0.4521 | 0.6469 | 0.0192 | 0.0197 | 0.0009 | 0.0167 | 0.0170 | 0.0238 |

**Systematic utility** · One point per option in each held-out menu.

![True and recovered price and attribute terms and their sum for the three logit models](results/logit_utility.png)

### Mixed logit

After the price estimate, entries are RMSEs. **Mean** and **variance** give the larger error across the two slopes. **Price term** through **Total** use expected utility given history. **Fixed draw** uses the same component and shocks for both distributions.

| Model | Price slope | Mean | Variance | Price term | Attribute 1 | Attribute 2 | Total | Fixed draw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Correlated normal | -1.1007 | 0.0426 | 0.0142 | 0.0006 | 0.0370 | 0.0308 | 0.0481 | 0.0499 |
| Two latent classes | -1.0992 | 0.0627 | 0.0590 | 0.0007 | 0.0544 | 0.0346 | 0.0647 | 0.0014 |
| Two normal components | -1.1049 | 0.0653 | 0.0582 | 0.0043 | 0.0563 | 0.0196 | 0.0598 | 0.0482 |

**Conditional means and variances** · One point per held-out person.

![True and recovered means and variances of both slopes, by model](results/moments.png)

**Expected utility** · One point per option in each held-out menu.

![True and recovered price and attribute contributions and their sum, by model](results/utility.png)

## Model comparisons

The two comparisons use different simulated populations. Within each comparison, the models share one training sample and a separate holdout sample.

### Substitution after a price increase

We fit logit, nested logit and cross-nested logit to choices from the cross-nested model. We raise one price by 0.5, hold the other prices fixed and repeat for each product. **NLL** is negative log likelihood per held-out choice before the increase. The remaining columns give RMSEs for changes in choice probability.

| Model | NLL | Own | Same brand | Same style | Neither |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logit | 0.810155 | 0.01564 | 0.01306 | 0.00680 | 0.00855 |
| Nested logit | 0.802606 | 0.00913 | 0.00479 | 0.00743 | 0.00418 |
| Cross-nested logit | 0.796206 | 0.00200 | 0.00141 | 0.00110 | 0.00086 |
| Known distribution | 0.796052 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |

**Change in probability** · One point per menu and price increase. Both axes use probability units.

![True and predicted price effects on the product itself and the three substitutes](results/substitution.png)

### Prediction on the same people

All six models fit choices from a mixture of two normals with no nests. Lower NLL per held-out choice is better. **Panel** scores all eight choices together. Parentheses give the quadrature order for continuous tastes. **Choice 4** uses history alone or updates the taste distribution with the first three choices. Fixed slopes need no update. The last two rows use the known moments or distribution.

| Model | Panel (41) | Panel (81) | Choice 1 | Choice 4, prior | Choice 4, updated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logit | 1.194029 | n/a | 1.201363 | 1.174010 | 1.174010 |
| Nested logit | 1.195679 | n/a | 1.203187 | 1.175488 | 1.175488 |
| Cross-nested logit | 1.195547 | n/a | 1.202640 | 1.175491 | 1.175491 |
| Correlated normal | 1.008340 | 1.008336 | 1.165801 | 1.137818 | 0.975010 |
| Two latent classes | 1.011386 | 1.011386 | 1.165558 | 1.141861 | 0.978343 |
| Two normal components | 0.994694 | 0.994694 | 1.163331 | 1.136387 | 0.961230 |
| Known moments, normal shape | 1.006872 | 1.006873 | 1.164579 | 1.132026 | 0.972751 |
| Known distribution | 0.993189 | 0.993189 | 1.160930 | 1.129849 | 0.960629 |

### Same menu, different histories

Two simulated shoppers see the same four shoes at equal prices. Their category queries, counts of zeros and ones in each category, and last 32 events are identical. Only two pairs of earlier values switch places. The means describe each shopper's predicted tastes. **Bold** marks the most likely first choice.

![The two histories differ only where events 8 and 55 exchange values and events 41 and 80 exchange values.](results/histories.png)

| Model | Shopper | Mean β₁ | Mean β₂ | A1 | A2 | B1 | B2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Correlated normal | 1 | -0.62 | -0.39 | **49.8%** | 16.4% | 13.2% | 20.6% |
| Correlated normal | 2 | 0.99 | 0.59 | 13.7% | 10.8% | 16.1% | **59.4%** |
| Two latent classes | 1 | -0.49 | -0.32 | **58.5%** | 11.1% | 7.4% | 23.0% |
| Two latent classes | 2 | 0.68 | 0.43 | 16.3% | 6.6% | 12.0% | **65.1%** |
| Two normal components | 1 | -0.64 | -0.39 | **57.9%** | 14.4% | 7.8% | 19.8% |
| Two normal components | 2 | 0.75 | 0.45 | 15.7% | 7.8% | 16.1% | **60.5%** |

[Run the example](shoppers.py) from the [saved fits](results/README.md#two-shoppers) with `python shoppers.py`. To raise the price of A1 for both shoppers, run `python shoppers.py --a1-price 0.5`.

## Reproduce the results

With [uv](https://docs.astral.sh/uv/) installed, run the following commands.

```bash
git clone https://github.com/rawatpranjal/TMLogit.git
cd TMLogit
uv venv --python 3.11.14
source .venv/bin/activate
uv pip install -r requirements.txt
python replicate.py
```

[`python replicate.py`](replicate.py) runs six recovery studies and two comparisons on one CPU thread. Each run writes to a new folder under `runs/`. Use `python tables.py` to check the math commands and tables against the [reference results](results/README.md). Use `python tables.py runs/full` to check your first run.

## Connections to the literature

- [Train, chapter 4, sections 4.2 and 4.4](https://eml.berkeley.edu/books/choice2nd/Ch04_p76-96.pdf) describes nested and generalized nested logit. As in [Biogeme's cross-nested example](https://biogeme.epfl.ch/sphinx/auto_examples/swissmetro/plot_b11a_cnl.html), the two allocations sum to one. Here all products share one split and all nests share one dissimilarity.
- [Train, *Discrete Choice Methods with Simulation*, chapter 6, p. 146, equations 6.2–6.3](https://eml.berkeley.edu/books/choice2nd/Ch06_p134-150.pdf) gives the panel likelihood. TMLogit conditions the mixing distribution on the encoded history.
- [Chen et al., *PinFM*, section 4.1, p. 5](https://arxiv.org/pdf/2507.12704v3#page=5) reuse sequence information across many candidate items. We reuse one history representation across menus and integration points. The two query heads and category ranks are specific to this simulation.
- [Li et al., *A mixture density network-embedded logit model*, equations 22–27, PDF pp. 10–12 and 29](https://doi.org/10.1016/j.tre.2026.104940) motivate the neural mixture with diagonal component covariances. Their model uses demographics, a Gumbel-softmax approximation and independent draws across choices. Our version uses event histories, sums over both components exactly and holds one taste vector fixed per person.

### Survey papers

- Vass et al. (2022). [Accounting for Preference Heterogeneity in Discrete-Choice Experiments: An ISPOR Special Interest Group Report](https://doi.org/10.1016/j.jval.2022.01.012). *Value in Health*, 25(5), pp. 685 to 694.
- Nouwens et al. (2025). [The Evolving Landscape of Discrete Choice Experiments in Health Economics: A Systematic Review](https://doi.org/10.1007/s40273-025-01495-y). *PharmacoEconomics*, 43, Table 6, p. 893.
- van Cranenburgh et al. (2022). [Choice modelling in the age of machine learning - Discussion paper](https://doi.org/10.1016/j.jocm.2021.100340). *Journal of Choice Modelling*, 42, 100340, Table 2.

## License

[MIT](LICENSE) · Pranjal Rawat
