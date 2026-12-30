# Reference results

Run `python replicate.py` from the repository root to regenerate the tables and figures. See [versions and seeds](recipe.json) and the [pinned dependencies](../requirements.txt). CPU libraries can affect the final digits.

[Each history](../simulation.py) contains six events per category for 16 categories, followed by 32 distractors. The two signals depend on the second most recent event in category A and the third most recent event in category B. Each study evaluates 2,048 new people per model. All models in a comparison use the same training and holdout panels. Each fit uses one start.

## Logit, nested logit and cross-nested logit

[The generator](../nest_simulation.py) uses the two mean functions from the normal model as fixed slopes given history. The three recovery samples share the histories, menus and uniforms of 32,768 training people. Each model generates its own choices. The labels `logit`, `nested` and `cross` identify the three choice rules.

| File | Contents |
| --- | --- |
| [logit_recovery.json](logit_recovery.json) | True and fitted parameters, errors for both slopes and all utility terms, choice probabilities, history swaps and loss relative to the generator |
| [logit_utility.png](logit_utility.png) | True and fitted systematic utility for every held-out option |
| [substitution.json](substitution.json) | Held-out loss, average true and fitted changes in choice probability, and errors for each destination |
| [substitution.png](substitution.png) | Changes for each of four separate price increases in every held-out menu |
| [nest_checks.json](nest_checks.json) | Probability, panel likelihood, gradient, special case and relabeling checks |

The [recovery checks](../nest_evaluation.py) use absolute error below 0.03 for the price slope and 0.04 for each nest parameter. RMSE limits are 0.08 per taste coefficient and 0.10 per utility term including the total. Excess loss must be below 0.003 per choice. The paired standard error uses variation across people. For each query, we swap the target value with the fifth most recent value in its category. Among histories that change, the direction of each slope change must agree with the simulator more than 95% of the time.

The substitution study reuses the cross-nested recovery fit and trains logit and nested logit on those same choices. Menu order is A1, A2, B1, B2. A and B denote brands. Styles 1 and 2 denote running and walking shoes. Each experiment raises one price by 0.5 from the original menu. Errors use all four changes per menu before averaging.

## Mixed logit recovery

Each model trains on 32,768 people. The generator uses soft attention over events. See `reads` and `HEAD` in [simulation.py](../simulation.py). The final fit uses epoch 28. Epoch 21 precedes the two increases in quadrature order. The label `class` means two latent classes. Component indices start at zero.

| File | Contents |
| --- | --- |
| [moments.png](moments.png) · [utility.png](utility.png) | True and fitted values for every held-out history and option, plotted by [figures.py](../figures.py) |
| [parameters.csv](parameters.csv) | Price, weights, centers, scales, conditional means, variances, covariance and correlation |
| [utility.csv](utility.csv) | Price and attribute terms, centers, shocks, total utility and the effects of weight and center errors |
| [cells.csv](cells.csv) | Parameter summaries by the two target bits |
| [projections.csv](projections.csv) | Regressions of the fitted head outputs on the two true history summaries |
| [labels.csv](labels.csv) | One permutation per model and a check for reversals across histories |
| [swaps.csv](swaps.csv) | Changes in the distribution and utility when two older events exchange values |
| [likelihood.csv](likelihood.csv) | Panel loss per choice, difference from the known distribution, paired standard error and integration checks |
| [flags.csv](flags.csv) | Every recovery target, error, limit and pass indicator |

In the utility file, `expected` compares conditional means. For `fixed_draw`, the evaluator supplies the same component and shocks to the generator and the fitted distribution. The `hidden_draw` and `oracle_hidden` rows compare realized systematic utility with the fitted and true conditional means, respectively. All exclude Gumbel noise. To attribute the error in expected utility, first change the weights at true centers and then change the centers at fitted weights. These signed changes add up. Their RMSEs generally do not.

## Prediction on one population

All six models train on the same 8,192 people. The generator uses the two target values directly. See `population` in [simulation.py](../simulation.py) and the two training schedules in [estimation.py](../estimation.py).

- [logit_comparison.json](logit_comparison.json) gives the exact panel and single-choice losses for the three models with tastes fixed by history. These models do not require quadrature. The population has no nests, so this comparison tests prediction only.
- [comparison.json](comparison.json) gives average losses and paired differences for the mixed models and the two known distributions. The `moment_rmse` order is mean 1, mean 2, variance 1, variance 2, covariance and correlation. Utility arrays give price, attribute 1, attribute 2 and total. The price experiment raises option zero's first-menu price by 0.5.
- [comparison_cells.csv](comparison_cells.csv) gives conditional moments in the four groups defined by the target bits.
- [audit.json](audit.json) compares the 13 and 41 node rules with an 81 node rule at fixed model weights. The largest change in an individual log probability can be much larger than the change in average loss.

### Two shoppers

[The example](../shoppers.py) uses the first holdout history where both swaps change a value and the two original target values differ. Selection uses only the history and queries. The two shoppers are variants of this one history. Swapping events 41 and 80 in category 4 gives shopper 1. Swapping events 8 and 55 in category 8 gives shopper 2. The [timeline](histories.png) counts from 1 at the oldest event. The target values at events 80 and 55 are both zero for shopper 1 and both one for shopper 2.

[The saved example](shoppers.json) contains both histories' values and the fitted taste distributions from the three mixed models above. The example menu sets centered prices to zero. Attribute 1 is −1.25 for brand A and +1.25 for brand B. Attribute 2 is −1.25 for running shoes and +1.25 for walking shoes. The code averages first-choice probabilities over tastes before any panel choices. It sums over classes exactly and uses 81 Gauss-Hermite nodes per dimension for each normal component.

### Attention check

[The diagnostic](../attention.py) reads the softmax weights used by the fitted [normal mixture](../mixture.py) in the prediction comparison. The simulator selects the second most recent event in the first category and the third most recent event in the second. The targets enter the check after training. The [attention graph](attention.png) shows both shoppers' shared weights. A hit requires the target to have a strictly higher weight than every other event.

[The saved results](attention.json) include both 128-event weight vectors, hit counts, mean weight on the target, and a control. We set only the learned recency bias to zero in a copy of the fitted model. We score both models on the same held-out panels with 13 quadrature nodes per dimension and recompute the pair's first-choice probabilities with 81. This check isolates the role of order in this simulation.

[The overview diagrams](../diagrams.py) show the [architecture](architecture.png) and [expected utility recovery](recovery.png). The recovery figure uses all 65,536 held-out options from the separate normal mixture recovery study.

## Numerical checks

[checks.json](checks.json) records differences from direct probabilities and finite differences. [specification.json](specification.json) checks that a separate network can represent each recovery generator before estimation starts. See the [study](../study.md) for model details. Run `python tables.py` from the repository root to check the reference tables. Pass a new full run directory to check a replication.
