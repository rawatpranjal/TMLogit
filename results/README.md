# Reference results

These files contain aggregates from one seeded run per model and experiment. Run `python replicate.py` from the repository root to produce a separate set. [Software versions and seeds](recipe.json) apply to both studies.

## Recovery on three separate populations

The row label `class` refers to the two latent classes. Use epoch 28 for the final results. Epoch 21 shows the estimates before the two increases in quadrature order. Component indices start at zero in the files.

| File | Contents |
| --- | --- |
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

- [comparison.json](comparison.json) gives average losses and paired differences. The `moment_rmse` order is mean 1, mean 2, variance 1, variance 2, covariance and correlation. Utility arrays give price, attribute 1, attribute 2 and total. The price experiment raises option zero's first-menu price by 0.5.
- [comparison_cells.csv](comparison_cells.csv) gives conditional moments in the four groups defined by the target bits.
- [audit.json](audit.json) compares the 13 and 41 node rules with an 81 node rule at fixed model weights. The largest change in an individual log probability can be much larger than the change in average loss.

## Numerical checks

[checks.json](checks.json) records differences from direct probabilities and finite differences. [specification.json](specification.json) checks that a separate network can represent each recovery generator before estimation starts. The [main README](../README.md) describes both designs and how to check the tables.
