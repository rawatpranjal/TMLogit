# Reference results

Run `python replicate.py` from the repository root to regenerate the tables and figures. See [versions and seeds](recipe.json) and the [pinned dependencies](../requirements.txt). CPU libraries can affect the final digits.

[Each history](../simulation.py) contains six events per category for 16 categories, followed by 32 distractors. The two signals depend on the second most recent event in category A and the third most recent event in category B. Both studies evaluate 2,048 new people per model.

## Recovery on three separate populations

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

## Comparison on one population

All three models train on the same 8,192 people. The generator uses the two target values directly. See `population` in [simulation.py](../simulation.py) and the two training schedules in [estimation.py](../estimation.py).

- [comparison.json](comparison.json) gives average losses and paired differences. The `moment_rmse` order is mean 1, mean 2, variance 1, variance 2, covariance and correlation. Utility arrays give price, attribute 1, attribute 2 and total. The price experiment raises option zero's first-menu price by 0.5.
- [comparison_cells.csv](comparison_cells.csv) gives conditional moments in the four groups defined by the target bits.
- [audit.json](audit.json) compares the 13 and 41 node rules with an 81 node rule at fixed model weights. The largest change in an individual log probability can be much larger than the change in average loss.

## Numerical checks

[checks.json](checks.json) records differences from direct probabilities and finite differences. [specification.json](specification.json) checks that a separate network can represent each recovery generator before estimation starts. See the [main README](../README.md) for the equations and table checks.
