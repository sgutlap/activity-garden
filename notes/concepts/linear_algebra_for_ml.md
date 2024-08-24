# Linear Algebra for ML (My Notes)

## Vectors and Matrices
- I stopped thinking of vectors as arrows and started thinking of them as feature containers.
- Matrix multiplication = composition of linear transformations.
- Shape checks prevent most silent bugs.

## Why Eigenvalues Mattered to Me
PCA finally made sense when I saw eigenvectors as directions of maximum preserved variance.

## Practical Rules
1. Always write dimensions beside equations.
2. If gradients explode, check scaling/normalization before blaming optimizer.
3. Dot products show up everywhere: similarity, projections, attention.

## Mini Example
Given $X \in \mathbb{R}^{n \times d}$ and weights $w \in \mathbb{R}^{d}$:
$$
y = Xw
$$
This one expression powers huge parts of linear models and neural layers.
