# Optimization and Gradient Descent

## What Finally Clicked
Gradient descent is just iterative local improvement in parameter space.

Update rule:
$$
\theta_{t+1} = \theta_t - \eta \nabla_\theta L(\theta_t)
$$

## Debug Heuristics
- If loss is NaN: lower learning rate, check normalization, inspect batch values.
- If training flatlines: test if gradients are near zero.
- If validation diverges but train improves: likely overfitting.

## Optimizers
- SGD: good baseline and easiest to reason about.
- Adam: usually faster, but can mask bad setup.

I now always start with a simple baseline even if I expect Adam to win.
