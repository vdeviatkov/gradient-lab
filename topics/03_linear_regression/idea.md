# Linear regression mathematics

[Topic and experiment](README.md) · [C++](cpp/README.md) · [NumPy](numpy/README.md) · [PyTorch](pytorch/README.md) · [JAX](jax/README.md)

For a feature vector $x \in \mathbb{R}^d$, linear regression predicts

$$
\hat y = w^T x + b.
$$

The implementation reports mean squared error (MSE),

$$
\mathrm{MSE} = \frac{1}{N}\sum_{i=1}^{N}(\hat y_i-y_i)^2,
$$

and the choice of loss scaling changes the step taken at a given learning rate.

The C++ implementation minimizes the half-MSE objective $\tfrac12\mathrm{MSE}$. Halving does
not move the optimum and it cancels the factor of two that differentiation produces, so for a
batch $B$ its gradients are

$$
\frac{\partial L}{\partial w_j}
= \frac{1}{|B|}\sum_{i \in B}(\hat y_i-y_i)x_{ij},
\qquad
\frac{\partial L}{\partial b}
= \frac{1}{|B|}\sum_{i \in B}(\hat y_i-y_i).
$$

NumPy, PyTorch, and JAX minimize the MSE itself, so their gradients carry the
factor of two the derivative produces:

$$
\frac{\partial L}{\partial w_j}
= \frac{2}{|B|}\sum_{i \in B}(\hat y_i-y_i)x_{ij},
\qquad
\frac{\partial L}{\partial b}
= \frac{2}{|B|}\sum_{i \in B}(\hat y_i-y_i).
$$

It takes the longer form so that its `gradient` method really is the gradient of the
`mean_squared_error` method beside it, which a central-difference test checks. The consequence is
that NumPy takes twice the C++ step at the same nominal learning rate. Halve the NumPy
rate to compare updates from identical weights on the same batch.

## The Hessian, the largest usable step, and the condition number

Because the objective is quadratic in $\theta$, its second derivative is one constant matrix,

$$
H = \frac{2}{N} \tilde X^T \tilde X,
$$

for the MSE convention, where $\tilde X$ is the design matrix with its leading column of ones.
Two of its properties decide everything about gradient descent on this problem.

**The largest step.** Along an eigenvector of $H$ with eigenvalue $\lambda$, one gradient step
multiplies the error by $1 - \eta\lambda$. Every such factor is below one in magnitude exactly
when $0 < \eta < 2/\lambda_{\max}$, so that is the stability boundary — not a heuristic but an
equality. The NumPy experiment computes $\lambda_{\max}$ by power iteration, predicts
$2/\lambda_{\max} = 0.600000000$, and tests rates 1% below and above that boundary.

**The number of steps.** With $\kappa = \lambda_{\max}/\lambda_{\min}$, the best fixed step
contracts the error by at most $(\kappa-1)/(\kappa+1)$ per iteration, so the iterations needed for
a fixed accuracy grow with $\kappa$. The experiment multiplies one feature by a constant, which
leaves the problem's meaning untouched and raises $\kappa$ from 2 to 12762, and the epochs rise
from 56 to 99481 — close to the linear growth the bound predicts. Standardizing the features
restores $\kappa \approx 1$ and the epoch count with it.

Full-batch gradient descent uses the entire dataset for one update. Stochastic gradient descent
uses one example per update. Mini-batch gradient descent lies between them. SGD and mini-batch
training shuffle an index vector with a recorded seed; they do not copy or mutate the dataset.
Every optimizer in the experiment starts from zero weights and bias so optimizer comparisons share the same
initial state.

## Closed-form reference

Appending a column of ones to the design matrix incorporates the bias into a parameter vector
$\theta = (b, w_1, \ldots, w_d)$. Setting the objective's gradient to zero gives the normal
equations

$$
(X^T X)\theta = X^T y.
$$

C++ builds the normal equations with loops. NumPy, PyTorch, and JAX use matrix products.
All four solve the system by explicit Gaussian elimination with partial pivoting.
Forming $X^T X$ is useful pedagogically but squares the condition number of $X$; QR or SVD is
preferable in production. A rank-deficient design matrix has no unique normal-equation solution,
so all four reject it.

Near-rank-deficiency is the harder case, because nothing raises. When two features are nearly
collinear the solution is unique but the valley around it is almost flat, so the individual
coefficients are determined only weakly while the combination the data actually constrains is
determined well. At separation $10^{-6}$ and seed `20260903`, the NumPy fit gives
coefficients near $(-310.79, 315.79)$. Their sum remains close to 5. The individual
coefficients are poorly determined even though predictions fit the training data closely.

## Evaluation

In addition to MSE, the model exposes

$$
R^2 = 1 - \frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}.
$$

$R^2$ is undefined when every target is identical, and the implementation reports that case as an
input error. Training convergence is explicit: when `target_mse` is positive, fitting stops only
after the measured full-training-set MSE reaches it. A value of zero disables early stopping and
runs the full epoch budget.
