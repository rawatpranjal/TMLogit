# TMLogit · Transformer Mixed Logit

TMLogit uses a transformer to learn how preferences vary with a person's history. We test how well three mixed logit models [recover known parameters](#parameter-recovery) and [predict choices for new people](#prediction-on-the-same-people) in simulated data.

The transformer maps 128 past events to a joint distribution over two taste coefficients, one per product attribute. The simulator draws one pair per person and uses it for all eight choices. Everyone shares the same price coefficient.

| Model | Predicted from history | Shared or fixed | Run recovery |
| --- | --- | --- | --- |
| Correlated normal | Mean and standard deviation of each coefficient | One shared correlation | [`python normal.py`](normal.py) |
| Two latent classes | Class probabilities | One shared coefficient pair per class | [`python latent_class.py`](latent_class.py) |
| Two normal components | Component probabilities, means and standard deviations | Correlation fixed at zero within each component | [`python mixture.py`](mixture.py) |

## Reproduce both experiments

With [uv](https://docs.astral.sh/uv/) installed, run the following commands.

```bash
git clone https://github.com/rawatpranjal/TMLogit.git
cd TMLogit
uv venv --python 3.11.14
source .venv/bin/activate
uv pip install -r requirements.txt
python replicate.py
```

[`python replicate.py`](replicate.py) runs both synthetic studies on one CPU thread and writes tables, figures and data to a new directory under `runs/`. Run `python tables.py` to lint the math and check the tables against the [reference results](results/README.md). Use `python tables.py runs/full` for your first run.

## Parameter recovery

Each model fits its own simulated population. After the price estimate (true slope −1.10), entries are root mean squared errors. **Mean** and **variance** report the larger error across the two slopes. **Price term** through **Total** use conditional expected utility. **Fixed draw** uses the same component and shocks for both distributions.

| Model | Price slope | Mean | Variance | Price term | Attribute 1 | Attribute 2 | Total | Fixed draw |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Correlated normal | -1.1007 | 0.0426 | 0.0142 | 0.0006 | 0.0370 | 0.0308 | 0.0481 | 0.0499 |
| Two latent classes | -1.0992 | 0.0627 | 0.0590 | 0.0007 | 0.0544 | 0.0346 | 0.0647 | 0.0014 |
| Two normal components | -1.1049 | 0.0653 | 0.0582 | 0.0043 | 0.0563 | 0.0196 | 0.0598 | 0.0482 |

### True vs. recovered

Each panel shows truth on the horizontal axis and the estimate on the vertical axis. The dashed line marks equality. Scales vary by panel.

**Conditional means and variances** · One point per held-out person.

![True and recovered means and variances of both slopes, by model](results/moments.png)

**Expected utility** · One point per menu option, before choice noise.

![True and recovered price and attribute contributions and their sum, by model](results/utility.png)

## Prediction on the same people

A mixture of two normals generated the common sample. Entries give negative log likelihood per choice. Lower is better. **Panel** gives the quadrature order per dimension in parentheses. **Choice 4** uses history alone or updates the taste distribution with choices 1–3. The last two rows use known moments or the full generating distribution. Each model uses one start.

| Model | Panel (41) | Panel (81) | Choice 1 | Choice 4, prior | Choice 4, updated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Correlated normal | 1.008340 | 1.008336 | 1.165801 | 1.137818 | 0.975010 |
| Two latent classes | 1.011386 | 1.011386 | 1.165558 | 1.141861 | 0.978343 |
| Two normal components | 0.994694 | 0.994694 | 1.163331 | 1.136387 | 0.961230 |
| Known moments, normal shape | 1.006872 | 1.006873 | 1.164579 | 1.132026 | 0.972751 |
| Known distribution | 0.993189 | 0.993189 | 1.160930 | 1.129849 | 0.960629 |

## Model and notation

### Utility

Each person $i=1,\ldots,N$ chooses among four options $j=1,\ldots,4$ on occasions $t=1,\ldots,8$. Each option has a centered price $p_{itj}$ and two attributes $x_{itj,1},x_{itj,2}$. All people share the price slope $\gamma$. The taste vector $\beta_i=(\beta_{i1},\beta_{i2})^\top$ varies across people.

$$
\begin{aligned}
V_{itj}(\beta_i) &=
\underbrace{\gamma p_{itj}} _ {\text{price}}
+\underbrace{\beta_{i1}x_{itj,1}} _ {\text{attribute 1}}
+\underbrace{\beta_{i2}x_{itj,2}} _ {\text{attribute 2}},\\
U_{itj} &= V_{itj}(\beta_i)+\varepsilon_{itj}.
\end{aligned}
$$

Independent standard Gumbel errors $\varepsilon_{itj}$ give the conditional logit probability

$$
P_{itj}(\beta)=
\frac{\exp V_{itj}(\beta)}{\sum_{m=1}^4 \exp V_{itm}(\beta)}.
$$

### From history to tastes

The [transformer](transformer.py) sees a history $H_i$ of 128 events and two category queries $q_i$. Event $s$ has category $c_{is}$, binary value $v_{is}$ and rank $r_{is}$, the number of later events in that category. Each head $d\in\lbrace 1,2\rbrace$ reads one query.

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

$Q_d$ and $K_d$ return learned vectors of length 24. $B_d$ and $E_d$ return scalars. The residual network $f$ combines the two heads. A linear layer $W h_i+b$ gives the history-dependent parameters. A raw scale $\xi$ gives a standard deviation $\log(1+\exp\xi)$. For two components, the log odds $\eta_i$ give $\pi_i=\mathrm{softmax}(0,\eta_i)$.

> [!NOTE]
> The encoder runs once per person in each forward pass. All menus, options and integration points reuse $h_i$.

### Three taste distributions

Let $C_i$ select one of $K$ components with $\Pr(C_i=k\mid h_i)=\pi_{ik}$ and let $z_i\sim\mathcal N(0,I_2)$ be independent of the component and history. Each $D$ is a diagonal matrix of standard deviations.

$$
\beta_i =
\begin{cases}
\mu_i+D_i L z_i & \text{correlated normal},\\
m_{C_i} & \text{two latent classes},\\
\mu_{iC_i}+D_{iC_i}z_i & \text{two normal components}.
\end{cases}
$$

- **[Correlated normal](normal.py)** learns $\mu_i,D_i$ from history. A shared scalar $\lambda$ sets $\rho=\lambda/\sqrt{1+\lambda^2}$ and the factor $L$ below.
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

### What the figures measure

Let $m_{ik}$ and $S_{ik}$ denote the mean and covariance in component $k$. The [conditional moments](evaluation.py) are

$$
\begin{aligned}
\bar\beta_i &= \sum_{k=1}^{K}\pi_{ik}m_{ik},\\
\Sigma_i &= \underbrace{\sum_k \pi_{ik} S_{ik}} _ {\text{within components}}
+\underbrace{\sum_k \pi_{ik}(m_{ik}-\bar\beta_i)(m_{ik}-\bar\beta_i)^\top} _ {\text{between components}}.
\end{aligned}
$$

The first grid plots $\bar\beta_i$ and the diagonal of $\Sigma_i$. The second uses [each term](utility.py) of $V_{itj}(\bar\beta_i)$. For latent classes, $S_{ik}=0$, so all variation comes from differences between class centers.

### Panel likelihood

Let $y_{it}$ denote the observed choice. For component $k$, transform fixed quadrature node $z_r$ into $\beta_{ikr}$ using the relevant distribution above. With normalized node weights $w_r$, the [optimizer](estimation.py) minimizes

$$
-\frac{1}{8N}\sum_{i=1}^{N}\log\left(
\sum_{k=1}^{K}\pi_{ik}\sum_{r=1}^{R} w_r
\underbrace{\prod_{t=1}^{8}P_{it,y_{it}}(\beta_{ikr})} _ {\text{one taste vector for all eight choices}}
\right).
$$

> [!IMPORTANT]
> The [panel likelihood](likelihood.py) averages the **product** of choice probabilities over tastes. Averaging each choice separately would give the person a new taste draw on every occasion.

The correlated normal has $K=1$ and $\pi_{i1}=1$. Both mixtures have $K=2$. Each latent class uses one point of weight one. Continuous slopes use $R=Q^2$ Gauss–Hermite points per component for $Q$ nodes per dimension. Fixed nodes and exact summation over classes let [gradients](checks.py) pass through the distribution parameters to the encoder.

## Connections to the literature

- [Train, *Discrete Choice Methods with Simulation*, chapter 6, p. 146, equations 6.2–6.3](https://eml.berkeley.edu/books/choice2nd/Ch06_p134-150.pdf) gives the panel likelihood. TMLogit conditions the mixing distribution on the encoded history.
- [Chen et al., *PinFM*, section 4.1, p. 5](https://arxiv.org/pdf/2507.12704v3#page=5) reuse sequence information across many candidate items. We reuse one history representation across menus and integration points. The two query heads and category ranks are specific to this simulation.
- [Li et al., *A mixture density network-embedded logit model*, equations 22–27, PDF pp. 10–12 and 29](https://doi.org/10.1016/j.tre.2026.104940) motivate the neural mixture with diagonal component covariances. Their model uses demographics, a Gumbel-softmax approximation and independent draws across choices. Our version uses event histories, sums over both components exactly and holds one taste vector fixed per person.

### Survey papers

- Vass et al. (2022). [Accounting for Preference Heterogeneity in Discrete-Choice Experiments: An ISPOR Special Interest Group Report](https://doi.org/10.1016/j.jval.2022.01.012). *Value in Health*, 25(5), pp. 685 to 694.
- Nouwens et al. (2025). [The Evolving Landscape of Discrete Choice Experiments in Health Economics: A Systematic Review](https://doi.org/10.1007/s40273-025-01495-y). *PharmacoEconomics*, 43, Table 6, p. 893.
- van Cranenburgh et al. (2022). [Choice modelling in the age of machine learning - Discussion paper](https://doi.org/10.1016/j.jocm.2021.100340). *Journal of Choice Modelling*, 42, 100340, Table 2.

## License

[MIT](LICENSE) · Pranjal Rawat
