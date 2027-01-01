# Mathematical theory

The definitions and results behind the library, in the order they build on one
another. Each entry uses only ideas defined above it or in a first-year course,
and links to a standard reference for the terms it relies on.

## 1. Probability

### Sigma-algebra

Pick a set $\Omega$, the **sample space**: the collection of every outcome the
experiment could have. A **sigma-algebra** on $\Omega$ is a collection
$\mathcal{F}$ of subsets of $\Omega$ that contains $\Omega$, contains the
complement $\Omega \setminus A$ of each member $A$, and contains the union
$A_1 \cup A_2 \cup \cdots$ of any countable list of members. The pair
$(\Omega, \mathcal{F})$ is called a **measurable space**.

The members of $\mathcal{F}$ are the sets we are allowed to ask about. Closure
under complements and countable unions means that if we can ask "does $A$
happen?" and "does $B$ happen?", we can also ask "does $A$ fail?" and "does
$A$ or $B$ (or a countable list of such) happen?". Taking $\mathcal{F}$ to be
every subset works for a finite $\Omega$, but not for the real line $\mathbb{R}$, which is
why the definition leaves room for something smaller.

See [Sigma-algebra](https://en.wikipedia.org/wiki/Sigma-algebra) and
[Sigma-Algebra, MathWorld](https://mathworld.wolfram.com/Sigma-Algebra.html).

### Measure and probability measure

A **measure** on a measurable space $(\Omega, \mathcal{F})$ is a function
$\mu : \mathcal{F} \to [0, \infty]$ with $\mu(\varnothing) = 0$ that is
**countably additive**: for any countable list of pairwise disjoint sets
$A_1, A_2, \dots$ in $\mathcal{F}$,

$$\mu\Big(\bigcup_i A_i\Big) = \sum_i \mu(A_i).$$

A **probability measure** is a measure $P$ with $P(\Omega) = 1$.

A measure assigns a size to each set you are allowed to ask about, and
additivity says that sizes of non-overlapping pieces add up. Fixing the total
size at $1$ turns "size" into "chance".

See [Measure](https://en.wikipedia.org/wiki/Measure_(mathematics)) and
[Probability measure](https://en.wikipedia.org/wiki/Probability_measure).

### Probability space and events

A **probability space** is a triple $(\Omega, \mathcal{F}, P)$ of a sample space,
a sigma-algebra on it, and a probability measure on that sigma-algebra. A set
$A \in \mathcal{F}$ is called an **event**, and $P(A)$ is the **probability** of
that event.

Everything else on this page lives on one probability space chosen at the
start. A fair die, for example, has $\Omega = \lbrace 1, \dots, 6 \rbrace$, $\mathcal{F}$
all subsets of $\Omega$, and $P(A) = |A|/6$.

![A fair die: the event of an even roll is shaded, and its probability is the sum of its outcomes](assets/theory/probability-space.png)

See [Probability space](https://en.wikipedia.org/wiki/Probability_space) and
[Probability Space, MathWorld](https://mathworld.wolfram.com/ProbabilitySpace.html).

Related pages: [Monty Hall problem](puzzles-and-paradoxes.md#monty-hall-problem), [de Méré's dice bets](puzzles-and-paradoxes.md#de-meres-dice-bets), [Birthday problem](puzzles-and-paradoxes.md#birthday-problem), [probability](probability.md) and [event](event.md).

### Axioms and first consequences

The definitions above say that probability satisfies three rules, the
**Kolmogorov axioms**: $P(A) \ge 0$ for every event, $P(\Omega) = 1$, and
$P$ is countably additive over disjoint events. A few facts follow at once.
For every event $A$, $P(\Omega \setminus A) = 1 - P(A)$, because $A$ and its
complement are disjoint and together make up $\Omega$. If $A \subseteq B$ then
$P(A) \le P(B)$, because $B$ is the disjoint union of $A$ and $B \setminus A$.
And for any events, $P(A \cup B) = P(A) + P(B) - P(A \cap B)$.

Together these show every probability lies between $0$ and $1$ and that
bigger events are never less likely.

See [Probability axioms](https://en.wikipedia.org/wiki/Probability_axioms).

Related pages: [Birthday problem](puzzles-and-paradoxes.md#birthday-problem).

### Conditional probability and independence

If $P(B) > 0$, the **conditional probability** of $A$ given $B$ is

$$P(A \mid B) = \frac{P(A \cap B)}{P(B)}.$$

Events $A$ and $B$ are **independent** if $P(A \cap B) = P(A) \cdot P(B)$. When
$P(B) > 0$, this says exactly that $P(A \mid B) = P(A)$: learning that $B$
happened does not change the chance of $A$.

Conditioning on $B$ restricts attention to the outcomes in $B$ and rescales so
that the new total is $1$. The result is again a probability measure, now on
the same space with $B$ playing the role of the whole.

See [Conditional probability](https://en.wikipedia.org/wiki/Conditional_probability)
and [Independence](https://en.wikipedia.org/wiki/Independence_(probability_theory)).

Related pages: [Two-child paradox](puzzles-and-paradoxes.md#two-child-paradox), [Bertrand's box paradox](puzzles-and-paradoxes.md#bertrands-box-paradox), [Monty Hall problem](puzzles-and-paradoxes.md#monty-hall-problem), [Conditioning on what you observe](use-cases.md#conditioning-on-what-you-observe), [Conditioning](index.md#conditioning).

### Total probability and Bayes' theorem

Suppose $B_1, B_2, \dots$ is a countable list of pairwise disjoint events with
$P(B_i) > 0$ whose union is $\Omega$. Then for every event $A$, the **law of
total probability** says

$$P(A) = \sum_i P(A \mid B_i) \cdot P(B_i).$$

**Bayes' theorem** reverses a conditional probability: if $P(A) > 0$ and
$P(B) > 0$,

$$P(B \mid A) = \frac{P(A \mid B) \cdot P(B)}{P(A)}.$$

The first formula follows by writing $A$ as the disjoint union of the pieces
$A \cap B_i$ and applying the definition of conditional probability to each.
The second is the definition applied twice, since both $P(A \mid B) \cdot P(B)$ and
$P(B \mid A) \cdot P(A)$ equal $P(A \cap B)$. Together they let you start from
"how likely is the evidence if $B_i$ is true?" and arrive at "how likely is
$B_i$ given the evidence?".

See [Law of total probability](https://en.wikipedia.org/wiki/Law_of_total_probability)
and [Bayes' theorem](https://en.wikipedia.org/wiki/Bayes'_theorem).

Related pages: [Base-rate fallacy with uncertain prevalence](puzzles-and-paradoxes.md#base-rate-fallacy-with-uncertain-prevalence), [Bertrand's box paradox](puzzles-and-paradoxes.md#bertrands-box-paradox).

## 2. Distributions

### Borel sets

The **Borel sigma-algebra** $\mathcal{B}$ on the real line $\mathbb{R}$ is the
smallest sigma-algebra that contains every open interval. Its members are the
**Borel sets**. Every interval, every countable set, and every set you can build
from these by complements and countable unions is Borel.

This is the sigma-algebra we use whenever we ask questions about real numbers in $\mathbb{R}$,
such as "is the value between $2$ and $3$?". It is large enough for every
question that comes up in practice, and small enough that probability can be
defined on it consistently.

See [Borel set](https://en.wikipedia.org/wiki/Borel_set).

### Random variable

A **random variable** on $(\Omega, \mathcal{F}, P)$ is a function
$X : \Omega \to \mathbb{R}$ such that for every Borel set $B$, the set
$\lbrace X \in B \rbrace = \lbrace \omega \in \Omega : X(\omega) \in B \rbrace$ belongs to $\mathcal{F}$.
A function with this property is called **measurable**.

A random variable is a number that depends on the outcome: the sum shown by two
dice, the height of a randomly chosen person. The measurability condition is
what makes "the chance that $X$ lies in $B$" a meaningful question, because it
guarantees that $\lbrace X \in B \rbrace$ is an event.

See [Random variable](https://en.wikipedia.org/wiki/Random_variable) and
[Measurable function](https://en.wikipedia.org/wiki/Measurable_function).

Related pages: [Which distribution?](which-distribution.md), [The pattern](use-cases.md#the-pattern).

### Distribution

The **distribution** (or **law**) of a random variable $X$ is the function
$P_X$ on Borel sets defined by

$$P_X(B) = P(X \in B).$$

It is itself a probability measure, on the measurable space
$(\mathbb{R}, \mathcal{B})$. We write $X \sim D$ to say that $X$ has
distribution $D$, and two random variables with the same distribution are said
to be **identically distributed**.

The distribution forgets which outcome produced which value and keeps only the
chances of the values. Two different experiments can give the same
distribution, and everything on this page about a single variable depends on
$X$ only through it. Constructing $P_X$ from $P$ and $X$ is called taking the
[pushforward](https://en.wikipedia.org/wiki/Pushforward_measure) of $P$ along
$X$.

See [Probability distribution](https://en.wikipedia.org/wiki/Probability_distribution).

Related pages: [Which distribution?](which-distribution.md), [distribution](distribution.md).

### Cumulative distribution function

The **cumulative distribution function** (cdf) of $X$ is

$$F_X(x) = P(X \le x), \qquad x \in \mathbb{R}.$$

It is non-decreasing, right-continuous, and satisfies
$\lim_{x \to -\infty} F_X(x) = 0$ and $\lim_{x \to +\infty} F_X(x) = 1$.
Moreover, $F_X$ determines the distribution of $X$: two random variables with
the same cdf have the same distribution.

The cdf is the one description that works for every random variable, whatever
its shape. The chance that $X$ lands in an interval is read off from it:
$P(a < X \le b) = F_X(b) - F_X(a)$.

![The cdf of a discrete variable is a staircase, and of a continuous variable a smooth curve](assets/theory/cdf.png)

See [Cumulative distribution function](https://en.wikipedia.org/wiki/Cumulative_distribution_function)
and [Distribution Function, MathWorld](https://mathworld.wolfram.com/DistributionFunction.html).

Related pages: [Memorylessness](puzzles-and-paradoxes.md#memorylessness), [distribution](distribution.md).

### Survival function

The **survival function** of $X$ is

$$S_X(x) = P(X > x) = 1 - F_X(x).$$

It is non-increasing, and it is the natural description when $X$ is a waiting
time or a lifetime: $S_X(t)$ is the chance of still waiting after $t$.

![The cdf and the survival function of an Exponential variable](assets/theory/survival.png)

See [Survival function](https://en.wikipedia.org/wiki/Survival_function).

Related pages: [Memorylessness](puzzles-and-paradoxes.md#memorylessness), [Exponential](which-distribution.md#exponential).

### Probability mass function

A random variable is **discrete** if there is a countable set $C$ with
$P(X \in C) = 1$. Its **probability mass function** (pmf) is

$$p_X(x) = P(X = x),$$

and it satisfies $\sum_{x \in C} p_X(x) = 1$ and
$P(X \in B) = \sum_{x \in B \cap C} p_X(x)$ for every Borel set $B$.

The pmf lists the chance of each possible value. For a fair die it equals
$1/6$ at each of $1, \dots, 6$. The cdf of a discrete variable is a staircase
that jumps by $p_X(x)$ at each $x$.

![A probability mass function, with the bars of one event shaded](assets/theory/pmf.png)

See [Probability mass function](https://en.wikipedia.org/wiki/Probability_mass_function).

Drawing $n$ items without replacement from $N$, of which $K$ are marked, gives the
**Hypergeometric** mass function

$$p_X(k) = \frac{\binom{K}{k} \binom{N - K}{n - k}}{\binom{N}{n}}$$

for the number $k$ of marked items drawn. See
[Hypergeometric distribution](https://en.wikipedia.org/wiki/Hypergeometric_distribution).

Related pages: [Hypergeometric](which-distribution.md#hypergeometric), [Binomial](which-distribution.md#binomial), [Categorical](which-distribution.md#categorical), [Poisson](which-distribution.md#poisson), [Geometric](which-distribution.md#geometric), [NegativeBinomial](which-distribution.md#negativebinomial).

### Probability density function

A random variable is **continuous** (more precisely, absolutely continuous) if
there is a function $f_X \ge 0$ with $\int_{-\infty}^{\infty} f_X(x) \mathrm{d}x = 1$
and

$$P(X \in B) = \int_B f_X(x) \mathrm{d}x$$

for every Borel set $B$. The function $f_X$ is the **probability density
function** (pdf) of $X$. The cdf is then $F_X(x) = \int_{-\infty}^x f_X(t) \mathrm{d}t$,
and $f_X = F_X'$ wherever $F_X$ is differentiable.

A density is not a probability: $P(X = x) = 0$ for every single $x$, and
$f_X(x)$ can exceed $1$. It measures how tightly probability is packed near
$x$, and probabilities come from integrating it over a set. The integral over
Borel sets is a [Lebesgue integral](https://en.wikipedia.org/wiki/Lebesgue_integration);
for intervals it is the ordinary integral.

![A probability density function, with the area over an interval shaded](assets/theory/pdf.png)

See [Probability density function](https://en.wikipedia.org/wiki/Probability_density_function)
and [Probability Density Function, MathWorld](https://mathworld.wolfram.com/ProbabilityDensityFunction.html).

Related pages: [Normal](which-distribution.md#normal), [Lognormal](which-distribution.md#lognormal), [Gamma](which-distribution.md#gamma), [Beta](which-distribution.md#beta), [Uniform](which-distribution.md#uniform).

### Quantile function

The **quantile function** (or **percent point function**, ppf) of $X$ is the
generalized inverse of its cdf,

$$F_X^{-1}(q) = \inf\lbrace x \in \mathbb{R} : F_X(x) \ge q \rbrace, \qquad 0 < q < 1.$$

The number $F_X^{-1}(q)$ is the **$q$-quantile** of $X$: the smallest $x$ such
that $X \le x$ with probability at least $q$. When $F_X$ is continuous and
strictly increasing this is the ordinary inverse of $F_X$.

The quantile function answers the reverse question to the cdf: instead of
"what is the chance of staying below $x$?", it asks "what value does $X$ stay
below with chance $q$?". It also gives a recipe for building any distribution
from a uniform one. If $U$ is uniformly distributed on $(0, 1)$, meaning
$F_U(u) = u$ there, then $F_X^{-1}(U)$ has the same distribution as $X$. This
is called **inverse transform sampling**.

![A quantile read off a cdf, and a Gamma variable built from uniform draws through its quantile function](assets/theory/quantile.png)

See [Quantile function](https://en.wikipedia.org/wiki/Quantile_function).

Related pages: [Summarize the result](use-cases.md#the-pattern), [Fermi estimate](puzzles-and-paradoxes.md#fermi-estimate), [Risk estimation](use-cases.md#risk-estimation).

## 3. Moments

### Mean

The **expectation** or **mean** of a random variable $X$ is

$$E[X] = \sum_x x p_X(x) \quad\text{or}\quad E[X] = \int_{-\infty}^{\infty} x f_X(x) \mathrm{d}x,$$

for a discrete or a continuous variable respectively, provided the sum or
integral converges absolutely. If it does not, $X$ has no mean.

The mean is the probability-weighted average of the values, the balance point
of the distribution. In general it is the integral of $X$ against $P$, and it
depends on $X$ only through its distribution.

See [Expected value](https://en.wikipedia.org/wiki/Expected_value) and
[Expectation Value, MathWorld](https://mathworld.wolfram.com/ExpectedValue.html).

Related pages: [Jensen's inequality](puzzles-and-paradoxes.md#jensens-inequality), [Volatility drag](puzzles-and-paradoxes.md#volatility-drag), [Inspection paradox](puzzles-and-paradoxes.md#inspection-paradox).

### Expectation of a function and linearity

For a function $g$ of $X$ (Borel measurable, as in the definition of a random
variable),

$$E[g(X)] = \sum_x g(x) p_X(x) \quad\text{or}\quad E[g(X)] = \int g(x) f_X(x) \mathrm{d}x,$$

whenever it converges absolutely. You do not need the distribution of $g(X)$
itself. Expectation is **linear**: for constants $a, b$ and random variables
$X, Y$ with means,

$$E[aX + bY] = a E[X] + b E[Y],$$

with no assumption about how $X$ and $Y$ depend on each other.

This rule is called the
[law of the unconscious statistician](https://en.wikipedia.org/wiki/Law_of_the_unconscious_statistician).
Every quantity below is the expectation of some function of one or two random
variables.

Related pages: [Jensen's inequality](puzzles-and-paradoxes.md#jensens-inequality).

### Variance and standard deviation

The **variance** of $X$ is the expected squared distance from the mean,

$$\operatorname{Var}(X) = E\big[(X - E[X])^2\big] = E[X^2] - E[X]^2,$$

and the **standard deviation** is $\sigma_X = \sqrt{\operatorname{Var}(X)}$.
They exist when $E[X^2]$ is finite.

Variance measures spread, and the standard deviation expresses it in the same
units as $X$. Two facts used constantly: $\operatorname{Var}(aX + b) =
a^2 \operatorname{Var}(X)$, so shifting does not change spread and scaling by
$a$ scales the standard deviation by $|a|$; and $\operatorname{Var}(X) = 0$
exactly when $X$ equals a constant with probability $1$.

![Two bell curves with the same mean and standard deviations 1 and 2](assets/theory/variance.png)

See [Variance](https://en.wikipedia.org/wiki/Variance) and
[Standard deviation](https://en.wikipedia.org/wiki/Standard_deviation).

Related pages: [Why sample variance divides by n - 1](puzzles-and-paradoxes.md#why-sample-variance-divides-by-n-1), [Catastrophic cancellation](puzzles-and-paradoxes.md#catastrophic-cancellation), [Rounding errors grow like the square root of n](puzzles-and-paradoxes.md#rounding-errors-grow-like-sqrtn).

### Median and mode

A **median** of $X$ is a number $m$ with $P(X \le m) \ge \tfrac12$ and
$P(X \ge m) \ge \tfrac12$. The number
$F_X^{-1}(\tfrac12)$, the $\tfrac12$-quantile, is always a median, and we call
it *the* median when several numbers qualify. A **mode** is a maximizer of the pmf (for a
discrete variable) or of the pdf (for a continuous one); it need not be unique.

The median splits the probability in half, and unlike the mean it always
exists and is not pulled around by rare extreme values. The mode is the single
most likely value, or the point of highest density.

![The mode, median and mean of a skewed density](assets/theory/mean-median-mode.png)

See [Median](https://en.wikipedia.org/wiki/Median) and
[Mode](https://en.wikipedia.org/wiki/Mode_(statistics)).

Related pages: [Volatility drag](puzzles-and-paradoxes.md#volatility-drag), [Fermi estimate](puzzles-and-paradoxes.md#fermi-estimate), [Lognormal](which-distribution.md#lognormal).

### Higher moments

The **$k$-th moment** of $X$ is $E[X^k]$, and the **$k$-th central moment** is
$E\big[(X - E[X])^k\big]$. The mean is the first moment and the variance is the
second central moment. If the $k$-th moment exists then so does every moment of
lower order.

Higher moments describe shape. The third standardized central moment,
$E[(X - E[X])^3]/\sigma_X^3$, measures lopsidedness, and the fourth measures how
heavy the tails are.

See [Moment](https://en.wikipedia.org/wiki/Moment_(mathematics)).

## 4. Several variables

### Joint distribution

Random variables $X$ and $Y$ on the same probability space have a **joint
distribution**, the probability measure

$$P_{X,Y}(B) = P\big((X, Y) \in B\big)$$

on the Borel sets of the plane $\mathbb{R}^2$ (the sigma-algebra generated by
the [product](https://en.wikipedia.org/wiki/Product_measure) of the two
copies of $\mathcal{B}$). The distributions of $X$ and $Y$ on their own are its
**marginals**. When it exists, the **joint density** $f_{X,Y}$ satisfies
$P((X, Y) \in B) = \iint_B f_{X,Y}$, and the marginal density of $X$ is
$f_X(x) = \int f_{X,Y}(x, y) \mathrm{d}y$. In the discrete case the **joint pmf** is
$p_{X,Y}(x, y) = P(X = x, Y = y)$ and $p_X(x) = \sum_y p_{X,Y}(x, y)$.

The joint distribution holds strictly more information than the two marginals:
it also records how the variables move together. This fact returns in
section 5.

![Pairs of correlated Normal variables, with each marginal distribution on the edges](assets/theory/joint.png)

See [Joint probability distribution](https://en.wikipedia.org/wiki/Joint_probability_distribution).

Related pages: [Distance between two random points](puzzles-and-paradoxes.md#distance-between-two-random-points), [Buffon's needle](puzzles-and-paradoxes.md#buffons-needle).

### Independent random variables

Random variables $X$ and $Y$ are **independent** if

$$P(X \in A,\ Y \in B) = P(X \in A) \cdot P(Y \in B)$$

for all Borel sets $A, B$. Equivalently, $F_{X,Y}(x, y) = F_X(x) \cdot F_Y(y)$ for all
$x, y$, which in turn means the joint pmf or pdf is the product of the
marginals. If $X$ and $Y$ are independent and have means, then
$E[XY] = E[X] \cdot E[Y]$.

This is the definition of independent events applied to every event that
$X$ can describe together with every event that $Y$ can describe. A list
$X_1, \dots, X_n$ is independent if the same product rule holds for all of them
at once. Variables that are independent and identically distributed are called
**i.i.d.**

See [Independence](https://en.wikipedia.org/wiki/Independence_(probability_theory))
and [i.i.d.](https://en.wikipedia.org/wiki/Independent_and_identically_distributed_random_variables).

Related pages: [Broken stick](puzzles-and-paradoxes.md#broken-stick), [Highest of several dice](puzzles-and-paradoxes.md#highest-of-several-dice), [When not to use it](use-cases.md#when-not-to-use-it).

### Conditional distribution

For an event $B$ with $P(B) > 0$, the **conditional distribution** of $X$ given
$B$ is $P(X \in A \mid B)$ for Borel sets $A$, which is again a distribution.
When $Y$ is discrete and $p_Y(y) > 0$, the conditional pmf of $X$ given
$Y = y$ is

$$p_{X \mid Y}(x \mid y) = \frac{p_{X,Y}(x, y)}{p_Y(y)}.$$

When $X$ and $Y$ have a joint density and $f_Y(y) > 0$, the conditional density
is

$$f_{X \mid Y}(x \mid y) = \frac{f_{X,Y}(x, y)}{f_Y(y)}.$$

Bayes' theorem takes the form
$f_{Y \mid X}(y \mid x) = f_{X \mid Y}(x \mid y) \cdot f_Y(y)/f_X(x)$, and likewise for
pmfs.

Conditioning on an event restricts the distribution to that event and rescales.
Conditioning on $Y = y$ for a continuous $Y$ has probability zero, so it cannot
use the formula for events directly; the density ratio above is taken as the
definition. The mean of the conditional distribution is the **conditional
expectation** $E[X \mid Y = y]$.

![A Normal density, and the same density conditioned on the event that the variable exceeds 1](assets/theory/conditional.png)

See [Conditional probability distribution](https://en.wikipedia.org/wiki/Conditional_probability_distribution).

Related pages: [Conditioning on what you observe](use-cases.md#conditioning-on-what-you-observe), [truncation](truncation.md), [Conditioning](index.md#conditioning) and [conditioning](conditioning.md).

### Covariance

The **covariance** of $X$ and $Y$ is

$$\operatorname{Cov}(X, Y) = E\big[(X - E[X])(Y - E[Y])\big] = E[XY] - E[X] \cdot E[Y],$$

defined when both have finite variance. Then $\operatorname{Cov}(X, X) =
\operatorname{Var}(X)$, and for all constants $a, b$,

$$\operatorname{Var}(aX + bY) = a^2 \operatorname{Var}(X) + b^2 \operatorname{Var}(Y) + 2ab \operatorname{Cov}(X, Y).$$

Covariance is positive when the variables tend to be above their means
together, negative when one tends to be high while the other is low, and
zero when neither tendency shows up. If $X$ and $Y$ are independent then
$\operatorname{Cov}(X, Y) = 0$, because $E[XY] = E[X] \cdot E[Y]$.

See [Covariance](https://en.wikipedia.org/wiki/Covariance) and
[Covariance, MathWorld](https://mathworld.wolfram.com/Covariance.html).

Related pages: [Conditioning](index.md#conditioning) and [conditioning](conditioning.md).

### Correlation

When $\sigma_X, \sigma_Y > 0$, the **correlation** (Pearson) of $X$ and $Y$ is

$$\rho_{X,Y} = \frac{\operatorname{Cov}(X, Y)}{\sigma_X \cdot \sigma_Y}.$$

It always satisfies $-1 \le \rho_{X,Y} \le 1$, and $|\rho_{X,Y}| = 1$ exactly
when $Y = aX + b$ with probability $1$ for some constants $a \neq 0$ and $b$.

Dividing by the standard deviations removes the units, so correlation measures
only the strength of the linear relationship, on a fixed scale. The variables
are called **uncorrelated** when $\rho_{X,Y} = 0$. Independent variables are
uncorrelated, but the converse fails: if $X$ is uniform on $(-1, 1)$ and
$Y = X^2$, then $\operatorname{Cov}(X, Y) = E[X^3] - E[X]E[X^2] = 0$ although
$Y$ is determined by $X$.

![Scatter plots of pairs with correlation 0.9, 0, -0.7, and a dependent pair with correlation near 0](assets/theory/correlation.png)

See [Pearson correlation coefficient](https://en.wikipedia.org/wiki/Pearson_correlation_coefficient)
and [Correlation Coefficient, MathWorld](https://mathworld.wolfram.com/CorrelationCoefficient.html).

Related pages: [Conditioning](index.md#conditioning) and [conditioning](conditioning.md).

## 5. The algebra of random variables

### Operations on random variables

Random variables are functions on the same sample space, so they can be added,
multiplied and scaled point by point:

$$(X + Y)(\omega) = X(\omega) + Y(\omega), \qquad (XY)(\omega) = X(\omega) \cdot Y(\omega),$$

and $(cX)(\omega) = c X(\omega)$ for a constant $c$. If $g : \mathbb{R} \to \mathbb{R}$ is
Borel measurable then $g(X)$ is a random variable too, and so is $X/Y$ when $Y$
is never zero. In every case the result is measurable, so it is again a random
variable on the same probability space.

The key point is that the operations act on random variables, not on
distributions. The variable $X + X$ is $2X$, whereas $X + X'$ for an
independent copy $X'$ is a different random variable, even though $X$ and $X'$
have the same distribution.

Related pages: [algebra](algebra.md), [functions](functions.md), [The pattern](use-cases.md#the-pattern).

### Algebra over $\mathbb{R}$

An **algebra over $\mathbb{R}$** is a vector space over $\mathbb{R}$ that also has a
multiplication, compatible with the vector-space operations. The set of random
variables on a fixed probability space, with the operations above, is a
**commutative algebra over $\mathbb{R}$** with identity: the constant variable
$1$.

This is the sense of "algebra" in distribution-algebra. It is unrelated to the
sigma-algebra of section 1: a sigma-algebra is a collection of events closed
under complements and countable unions, while this algebra is a collection of
random variables closed under sums, products and scalings. The two meet in
indicator variables, $\mathbf{1}_A(\omega) = 1$ if $\omega \in A$ and $0$
otherwise: $\mathbf{1}_A \cdot \mathbf{1}_B = \mathbf{1}_{A \cap B}$, and
$E[\mathbf{1}_A] = P(A)$.

See [Algebra over a field](https://en.wikipedia.org/wiki/Algebra_over_a_field)
and [Commutative algebra](https://en.wikipedia.org/wiki/Commutative_algebra).

Related pages: [algebra](algebra.md).

### Distributions of functions and sums

The distribution of $g(X)$ is determined by the distribution of $X$ alone:
$P(g(X) \in B) = P_X(g^{-1}(B))$. For a sum, however, you need both variables.
If $X$ and $Y$ are independent, the distribution of $X + Y$ is the
**convolution** of the two distributions. In the discrete case,

$$p_{X+Y}(z) = \sum_x p_X(x) \cdot p_Y(z - x),$$

and in the continuous case

$$f_{X+Y}(z) = \int_{-\infty}^{\infty} f_X(x) \cdot f_Y(z - x) \mathrm{d}x.$$

Convolution is commutative and associative, so sums of independent variables can be
grouped in any order. Many named distributions are closed under it: the sum of
two independent Normal variables is Normal, with the means and the variances
added.

The difference $X - Y = X + (-Y)$ is a convolution too. For two independent
$\mathrm{Exponential}(\lambda)$ waiting times it has density
$\frac{\lambda}{2} e^{-\lambda |z|}$, the
[Laplace distribution](https://en.wikipedia.org/wiki/Laplace_distribution) with
location $0$ and scale $1 / \lambda$.

A quotient can be exact too. Let $X \sim \mathrm{Gamma}(k_1, \theta)$ and
$Y \sim \mathrm{Gamma}(k_2, \theta)$ be independent, and put $S = X + Y$ and
$W = X / S$, so that $X = ws$ and $Y = (1 - w)s$. The change of variables has
Jacobian $s$, and the joint density splits into two factors,

$$f_{W,S}(w, s) = \frac{w^{k_1 - 1} (1 - w)^{k_2 - 1}}{B(k_1, k_2)} \cdot
\frac{s^{k_1 + k_2 - 1} e^{-s / \theta}}{\Gamma(k_1 + k_2)\, \theta^{k_1 + k_2}}.$$

So the share $X / (X + Y)$ is $\mathrm{Beta}(k_1, k_2)$, the total $X + Y$ is
$\mathrm{Gamma}(k_1 + k_2, \theta)$, and the two are independent.

![The distribution of one die and of the sum of two independent dice](assets/theory/convolution.png)

See [Convolution of probability distributions](https://en.wikipedia.org/wiki/Convolution_of_probability_distributions).

Related pages: [Laplace](which-distribution.md#laplace), [Gamma](which-distribution.md#gamma), [Beta](which-distribution.md#beta), [Sicherman dice](puzzles-and-paradoxes.md#sicherman-dice), [Highest of several dice](puzzles-and-paradoxes.md#highest-of-several-dice), [Counting events](use-cases.md#counting-events), [Growth and compounding](use-cases.md#growth-and-compounding).

### Weibull distribution and weakest links

The **Weibull distribution** with shape $k > 0$ and scale $\lambda > 0$ has survival
function

$$P(X > x) = e^{-(x / \lambda)^k}, \qquad x \ge 0.$$

It is what a power of an Exponential looks like: if $E$ is Exponential with mean 1,
then $X = \lambda E^{1/k}$. So $c X$ and $X^p$, for $c, p > 0$, are Weibull again. Its
**hazard rate**, the rate of failure among those still working, is
$\frac{k}{\lambda} (x / \lambda)^{k - 1}$. With $k = 2$ and $\lambda = \sigma \sqrt{2}$ it is the
**Rayleigh distribution**, the distance from the origin of a point whose two coordinates
are independent $\mathcal{N}(0, \sigma^2)$.

A chain breaks at its weakest link, and independent survival functions multiply,
$P(\min(X, Y) > x) = P(X > x) \cdot P(Y > x)$. For two Weibulls with the same shape
the exponents add, so the minimum is Weibull with
$\lambda^{-k} = \lambda_1^{-k} + \lambda_2^{-k}$. The Weibull is one of the few
limits that the smallest of many independent positive values can have, which is why it
models the strength of materials.

See [Weibull distribution](https://en.wikipedia.org/wiki/Weibull_distribution).

Related pages: [Weibull](which-distribution.md#weibull), [Rayleigh](which-distribution.md#rayleigh).

### Power laws and the Pareto distribution

The **Pareto distribution** with shape $\alpha > 0$ and scale $x_m > 0$ has survival
function

$$P(X > x) = (x / x_m)^{-\alpha}, \qquad x \ge x_m.$$

Such a **power law** looks the same at every scale: given $X > t$ with $t \ge x_m$,
the ratio $X / t$ is Pareto with scale 1 and the same $\alpha$. The $n$-th moment is
finite only when $n < \alpha$. So the mean is infinite for $\alpha \le 1$, and for
$\alpha \le 2$ the variance is infinite and the central limit theorem fails.

It is the exponential of an Exponential: if $E$ is Exponential with rate $\alpha$,
then $x_m e^{E}$ is Pareto, so the logarithm of a Pareto is a shifted Exponential.
Independent survival functions multiply, so the minimum of two Paretos with the same
$x_m$ has shape $\alpha_1 + \alpha_2$. Shifted down to start at 0, $X - x_m$, it is the
**Lomax distribution**.

See [Pareto distribution](https://en.wikipedia.org/wiki/Pareto_distribution).

Related pages: [Pareto](which-distribution.md#pareto), [Lomax](which-distribution.md#lomax).

### Reciprocals and the inverse gamma distribution

If $X$ is positive with density $f_X$, its reciprocal $Y = 1 / X$ has density
$f_Y(y) = f_X(1 / y) / y^2$, and $P(Y \le y) = P(X \ge 1 / y)$. When $X$ is Gamma with
shape $\alpha$ and scale $1 / \beta$, the result is the **inverse gamma distribution**,

$$f_Y(y) = \frac{\beta^{\alpha}}{\Gamma(\alpha)} y^{-\alpha - 1} e^{-\beta / y}, \qquad y > 0.$$

So $c / X$ and $c Y$, for $c > 0$, stay within the pair of families. Small values of $X$
become large values of $Y$, which gives $Y$ a power-law tail: its $n$-th moment is
finite only when $n < \alpha$. It is the conjugate prior for the unknown variance of a
Normal with known mean: after seeing data, the variance is still inverse gamma.

See [Inverse-gamma distribution](https://en.wikipedia.org/wiki/Inverse-gamma_distribution).

Related pages: [InverseGamma](which-distribution.md#inversegamma), [Gamma](which-distribution.md#gamma).

### Numerical convolution

Most sums have no closed form, but the convolution can still be computed. Replace
each $X_i$ by the nearest point $\hat X_i$ of a grid with step $h$, so
$\hat X_i$ is discrete with
$P(\hat X_i = jh) = P\bigl((j - \tfrac12) h < X_i \le (j + \tfrac12) h\bigr)$.
The mass function of $\hat S = \hat X_1 + \dots + \hat X_k$ is then a discrete
convolution. A [fast Fourier transform](https://en.wikipedia.org/wiki/Fast_Fourier_transform)
turns convolution into multiplication, so $n$ grid points cost about $n \log n$
operations instead of $n^2$, and equal terms cost one power of one transform.

Each rounding moves a term by at most $h/2$, so $|S - \hat S| \le kh/2$, and therefore

$$P\bigl(\hat S \le s - kh/2\bigr) \le P(S \le s) \le P\bigl(\hat S \le s + kh/2\bigr).$$

The two outer probabilities are known, which bounds the error of the computed cdf
with no assumption on the densities. Unbounded terms are first cut at quantiles
that leave a tiny probability $\varepsilon$ in each tail, which adds at most
$2k\varepsilon$ to the error. A very heavy tail needs a range so wide that the step
becomes too coarse, and then sampling is the better tool.

Two refinements help sums of many or long-tailed terms. The roundings of many
independent terms mostly cancel, so by
[Hoeffding's inequality](https://en.wikipedia.org/wiki/Hoeffding%27s_inequality) their
total is almost always of the order of $h \cdot \sqrt{k}$ rather than $h \cdot k$. And a
grid need not reach every possible total: a
[Chernoff bound](https://en.wikipedia.org/wiki/Chernoff_bound) says which totals carry
the probability, and covering only those allows a much smaller step.

Related pages: [numeric](numeric.md).

### Random sums

A **random sum** adds up a random number of terms,

$$S = X_1 + X_2 + \dots + X_N,$$

with $S = 0$ when $N = 0$. Here the count $N$ takes the values $0, 1, 2, \dots$ and the
$X_i$ are independent copies of one variable $X$, independent of $N$. The yearly total
of insurance claims is one: a random number of claims, each of a random size. The
distribution of $S$ is called a **compound distribution**. Conditioning on $N = n$
leaves an ordinary sum of $n$ terms, so by the
[law of total probability](#total-probability-and-bayes-theorem) its mean and variance are

$$E[S] = E[N] \cdot E[X], \qquad \operatorname{Var}(S) = E[N] \cdot \operatorname{Var}(X) + \operatorname{Var}(N) \cdot E[X]^2.$$

The second variance term comes from not knowing how many terms there are. A random sum
is not the product $N \cdot X$, which multiplies the count by a single draw and so has
a larger spread. The same conditioning gives the whole distribution as a
[mixture](https://en.wikipedia.org/wiki/Mixture_distribution) of sums:
$P(S \le s) = \sum_n P(N = n) \cdot P(X_1 + \dots + X_n \le s)$.

![A Poisson number of claims, the size of one claim, and their total](assets/theory/random-sum.png)

When the sum of $n$ terms has a name, as for Gamma terms, whose sum is
Gamma again, this mixture is computed as it stands: a series over the values of $N$
that carry the probability. Otherwise the whole distribution comes from
[transforms](https://en.wikipedia.org/wiki/Characteristic_function_(probability_theory)).
If $G_N(z) = E[z^N]$ is the
[probability generating function](https://en.wikipedia.org/wiki/Probability-generating_function)
of the count, then

$$\varphi_S(t) = G_N\bigl(\varphi_X(t)\bigr).$$

On a grid, one [fast Fourier transform](#numerical-convolution) gives $\varphi_X$,
$G_N$ is applied to it, and a second transform gives the probabilities of $S$. The grid
must be long enough that large totals don't wrap around to the start, which the
[Chernoff bound](https://en.wikipedia.org/wiki/Chernoff_bound)

$$P(S \ge L) \le G_N\bigl(E[e^{\theta X}]\bigr) \cdot e^{-\theta L} \qquad (\theta > 0)$$

guarantees. Rounding each term to the grid moves it by at most $h/2$, where $h$ is the
step. These moves are independent with a mean close to $0$, so by
[Hoeffding's inequality](https://en.wikipedia.org/wiki/Hoeffding%27s_inequality)
the total of $n$ of them is almost always of the order of $h \cdot \sqrt{n}$ rather
than $h \cdot n$, which keeps the error bound small even for large counts.

Some pairs have a closed form. When each term is $1$ with probability $q$ and $0$
otherwise, $S$ counts the events that survive an independent coin toss each, which is
called **thinning**: a Poisson count with rate $\lambda$ becomes Poisson with rate
$\lambda q$, a Binomial$(n, p)$ count becomes Binomial$(n, pq)$, and a Negative
Binomial$(r, p)$ count becomes Negative Binomial$(r, p / (p + q(1 - p)))$. When $N$ can
be $0$ and the terms are continuous, $S$ has both a point mass $P(S = 0) = P(N = 0)$ and
a density, so it is neither discrete nor continuous. A Poisson number of Gamma terms is
the [Tweedie](https://en.wikipedia.org/wiki/Tweedie_distribution) case of this.

See [Compound probability distribution](https://en.wikipedia.org/wiki/Compound_probability_distribution)
and [Compound Poisson distribution](https://en.wikipedia.org/wiki/Compound_Poisson_distribution).

Related pages: [Risk estimation](use-cases.md#risk-estimation), [Counting events](use-cases.md#counting-events), [compound](compound.md).

### Dependence changes the result

The distribution of $X + Y$ is **not** determined by the distributions of $X$
and $Y$ separately. Take $X$ with $P(X = 0) = P(X = 1) = \tfrac12$. For $X'$
an independent copy, $X + X'$ equals $0$, $1$, $2$ with probabilities
$\tfrac14, \tfrac12, \tfrac14$. But $X + X = 2X$ equals $0$ or $2$ with
probability $\tfrac12$ each, and $X + (1 - X) = 1$ with probability $1$, even
though $X$, $X'$ and $1 - X$ all have the same distribution.

The mean of the sum does not depend on the dependence, since
$E[X + Y] = E[X] + E[Y]$. The variance does, through the covariance term:
$\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) +
2\operatorname{Cov}(X, Y)$. In the three examples above the covariances are
$0$, $\tfrac14$ and $-\tfrac14$, giving variances $\tfrac12$, $1$ and $0$.

![The sum of a coin and an independent copy, of a coin and itself, and of a coin and its opposite](assets/theory/dependence.png)

Related pages: [When not to use it](use-cases.md#when-not-to-use-it), [Independence](index.md#independence).

## 6. Limit theorems

### The Normal distribution

The **Normal distribution** with mean $\mu$ and variance $\sigma^2 > 0$,
written $N(\mu, \sigma^2)$, is the continuous distribution with density

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\Big(-\frac{(x - \mu)^2}{2\sigma^2}\Big).$$

The case $N(0, 1)$ is the **standard Normal**, with cdf written $\Phi$.

Its mean is $\mu$ and its variance is $\sigma^2$. If $X \sim N(\mu, \sigma^2)$,
then $(X - \mu)/\sigma \sim N(0, 1)$, so every Normal is a shifted and scaled
standard Normal. It is defined here because the central limit theorem needs
it.

See [Normal distribution](https://en.wikipedia.org/wiki/Normal_distribution) and
[Normal Distribution, MathWorld](https://mathworld.wolfram.com/NormalDistribution.html).

Related pages: [Normal](which-distribution.md#normal), [Ratio of Normals is heavy-tailed](puzzles-and-paradoxes.md#ratio-of-normals-is-heavy-tailed).

### Modes of convergence

Let $X_1, X_2, \dots$ and $X$ be random variables. We say $X_n \to X$

* **in probability** if $P(|X_n - X| > \varepsilon) \to 0$ for every $\varepsilon > 0$;
* **almost surely** if $P(X_n \to X) = 1$, that is, the sequence of numbers
  $X_n(\omega)$ converges to $X(\omega)$ for all outcomes $\omega$ outside an
  event of probability $0$;
* **in distribution** if $F_{X_n}(x) \to F_X(x)$ at every $x$ where $F_X$ is
  continuous.

Almost sure convergence implies convergence in probability, which implies
convergence in distribution. The reverse implications fail in general. The
first two say that the variables themselves settle down; the last says only
that their distributions do.

See [Convergence of random variables](https://en.wikipedia.org/wiki/Convergence_of_random_variables).

Related pages: [Brownian motion as the limit of small steps](puzzles-and-paradoxes.md#brownian-motion-as-the-limit-of-small-steps).

### Markov and Chebyshev inequalities

For a random variable $Y \ge 0$ with a mean and any $a > 0$, **Markov's
inequality** states

$$P(Y \ge a) \le \frac{E[Y]}{a}.$$

For a random variable $X$ with mean $\mu$ and variance $\sigma^2$ and any
$k > 0$, **Chebyshev's inequality** states

$$P(|X - \mu| \ge k) \le \frac{\sigma^2}{k^2}.$$

Markov's follows from $a \mathbf{1}_{\lbrace Y \ge a \rbrace} \le Y$ by taking expectations.
Chebyshev's is Markov's applied to $Y = (X - \mu)^2$ with $a = k^2$. They say
that a variable cannot be far from its mean unless its variance is large, which
is the idea behind the law of large numbers.

![Tail probabilities and the Markov and Chebyshev bounds above them](assets/theory/tail-bounds.png)

See [Markov's inequality](https://en.wikipedia.org/wiki/Markov's_inequality) and
[Chebyshev's inequality](https://en.wikipedia.org/wiki/Chebyshev's_inequality).

### Law of large numbers

Let $X_1, X_2, \dots$ be i.i.d. random variables with mean $\mu$, and let
$\bar X_n = (X_1 + \cdots + X_n)/n$ be their **sample mean**. The **weak law of
large numbers** says $\bar X_n \to \mu$ in probability. The **strong law of
large numbers** says $\bar X_n \to \mu$ almost surely.

The average of many independent repetitions settles on the mean, which is why
probabilities can be read as long-run frequencies (apply the law to indicator
variables). When the variance $\sigma^2$ is finite, the weak law follows from
Chebyshev's inequality: $\operatorname{Var}(\bar X_n) = \sigma^2/n$, so
$P(|\bar X_n - \mu| \ge \varepsilon) \le \sigma^2/(n\varepsilon^2) \to 0$. The
laws themselves need only that the mean exists.

![Running averages of Exponential draws settling on the mean](assets/theory/law-of-large-numbers.png)

See [Law of large numbers](https://en.wikipedia.org/wiki/Law_of_large_numbers)
and [Law of Large Numbers, MathWorld](https://mathworld.wolfram.com/LawofLargeNumbers.html).

Related pages: [Monte Carlo simulation, minus the loops](use-cases.md#monte-carlo-simulation-minus-the-loops), [Is this coin fair?](puzzles-and-paradoxes.md#is-this-coin-fair).

### Central limit theorem

Let $X_1, X_2, \dots$ be i.i.d. with mean $\mu$ and finite variance
$\sigma^2 > 0$. Then the standardized sample mean converges in distribution to
the standard Normal:

$$\frac{\bar X_n - \mu}{\sigma/\sqrt n} \longrightarrow N(0, 1) \quad\text{in distribution},$$

that is, $P\big((\bar X_n - \mu)\sqrt n/\sigma \le x\big) \to \Phi(x)$ for every $x$.

The law of large numbers says the sample mean approaches $\mu$; this theorem
describes the size and shape of the remaining error. It is of order
$\sigma/\sqrt n$, and it is close to a Normal bell curve whatever the shape
of the distribution of the $X_i$. This is why sums and averages of many small
independent contributions are so often approximately Normal.

![Standardized averages of Exponential draws approaching the standard Normal curve](assets/theory/central-limit-theorem.png)

See [Central limit theorem](https://en.wikipedia.org/wiki/Central_limit_theorem)
and [Central Limit Theorem, MathWorld](https://mathworld.wolfram.com/CentralLimitTheorem.html).

Related pages: [Central limit theorem](puzzles-and-paradoxes.md#central-limit-theorem), [Brownian motion as the limit of small steps](puzzles-and-paradoxes.md#brownian-motion-as-the-limit-of-small-steps), [Normal](which-distribution.md#normal).

### Normal approximation

The central limit theorem suggests replacing a sum $S$ of many independent terms
by the Normal with the same mean and variance,

$$S \approx \mathcal{N}\big(E[S], \mathrm{Var}(S)\big).$$

This is an approximation and not an identity. Its error is measured by the
[Kolmogorov–Smirnov distance](#goodness-of-fit) $\sup_x |F_S(x) - \Phi_S(x)|$
between the cdf of $S$ and that of the Normal, the largest amount by which any
probability $P(S \le x)$ can be off. For a sum of i.i.d. terms with a finite third
moment, the Berry–Esseen theorem says it shrinks at least as fast as $1/\sqrt n$.

A whole-number $S$ has a cdf with jumps, which no continuous curve can follow. The
**continuity correction** compares $P(S \le k)$ with the Normal cdf at
$k + \tfrac12$.

Unlike [fitting](#method-of-moments), which estimates parameters from observed
data, an approximation starts from a known distribution and has no sampling noise.

See [Berry–Esseen theorem](https://en.wikipedia.org/wiki/Berry%E2%80%93Esseen_theorem)
and [Continuity correction](https://en.wikipedia.org/wiki/Continuity_correction).

Related pages: [Central limit theorem](puzzles-and-paradoxes.md#central-limit-theorem), [Fitting versus approximating](fitting-data.md#fitting-versus-approximating), [Normal](which-distribution.md#normal).

### Lognormal approximations

A sum of Lognormals $S = X_1 + \dots + X_n$ is not Lognormal, but a single Lognormal
is often close to it. Two methods choose which one.

**Fenton-Wilkinson** takes the Lognormal with the mean and variance of the sum. If
$\log X_i$ are jointly Normal with means $\mu_i$ and covariances $c_{ij}$, then with
$m_i = e^{\mu_i + c_{ii}/2}$,

$$E[S] = \sum_i m_i, \qquad \mathrm{Var}(S) = \sum_{i,j} m_i \cdot m_j \cdot \big(e^{c_{ij}} - 1\big).$$

**Schwartz-Yeh** matches the mean and variance of $\log S$ instead, one term at a
time. With $Z$ the logarithm of a partial sum, treated as Normal, $Y$ the logarithm of
the next term and $W = Y - Z$,

$$\log\big(e^Z + e^Y\big) = Z + \log\big(1 + e^W\big),$$

and the mean and variance of the right side are integrals over one Normal variable.
[Stein's lemma](https://en.wikipedia.org/wiki/Stein%27s_lemma) gives the covariance of
the new partial sum with each remaining logarithm $Y_j$:
$(1 - p) \cdot \mathrm{Cov}(Z, Y_j) + p \cdot \mathrm{Cov}(Y, Y_j)$, where
$p = E\big[1 / (1 + e^{-W})\big]$.

The table shows the [Kolmogorov–Smirnov distance](#goodness-of-fit) from a sum of
independent Lognormals with mean $1$, and its 99th percentile.

| Terms | Variance of each | Distance, Fenton-Wilkinson | Distance, Schwartz-Yeh | 99th percentile: sum | Fenton-Wilkinson | Schwartz-Yeh |
|---|---|---|---|---|---|---|
| 2 | 0.25 | 0.002 | 0.002 | 4.20 | 4.19 | 4.18 |
| 10 | 0.25 | 0.002 | 0.002 | 14.3 | 14.2 | 14.2 |
| 2 | 1 | 0.011 | 0.004 | 7.21 | 7.18 | 6.96 |
| 10 | 1 | 0.010 | 0.008 | 19.9 | 19.6 | 19.1 |
| 2 | 4 | 0.035 | 0.007 | 12.8 | 13.2 | 11.7 |
| 10 | 4 | 0.047 | 0.016 | 32.8 | 32.6 | 27.7 |

Both are very close when the terms have a small spread. As it grows, Schwartz-Yeh
stays closer for most probabilities, while Fenton-Wilkinson is usually better far in
the upper tail. Where a probability matters, use the sum itself, which is
[computed numerically](#numerical-convolution) with an error bound.

See [Log-normal distribution](https://en.wikipedia.org/wiki/Log-normal_distribution#Related_distributions).

Related pages: [Lognormal](which-distribution.md#lognormal), [approximation](approximation.md).

### When the theorems do not apply

The **Cauchy distribution** has density $f(x) = \dfrac{1}{\pi(1 + x^2)}$. The
integral defining its mean does not converge absolutely, so it has no mean and
no variance. Neither theorem above applies to it. In fact the sample mean of
$n$ i.i.d. Cauchy variables has the same distribution as a single one, however
large $n$ is.

Averaging does not tame a distribution whose tails are too heavy. The
hypotheses of the theorems, a finite mean for the law of large numbers and a
finite variance for the central limit theorem, cannot be dropped.

![Running averages of Normal draws settle, while running averages of Cauchy draws keep jumping](assets/theory/cauchy-running-mean.png)

See [Cauchy distribution](https://en.wikipedia.org/wiki/Cauchy_distribution).

The **Student's t distribution** with $\nu$ degrees of freedom sits between the
Cauchy and the Normal. It is the law of $Z / \sqrt{V / \nu}$ for independent
$Z \sim \mathcal{N}(0, 1)$ and $V \sim \chi^2(\nu)$. It has a mean only for
$\nu > 1$ and a variance only for $\nu > 2$, and $\nu = 1$ is the Cauchy. As
$\nu \to \infty$ it approaches the standard Normal. See
[Student's t-distribution](https://en.wikipedia.org/wiki/Student%27s_t-distribution).

Related pages: [StudentT](which-distribution.md#studentt), [Cauchy](which-distribution.md#cauchy), [Ratio of Normals is heavy-tailed](puzzles-and-paradoxes.md#ratio-of-normals-is-heavy-tailed), [Lighthouse problem](puzzles-and-paradoxes.md#lighthouse-problem).

## 7. Fitting

### Likelihood and maximum likelihood

Suppose $x_1, \dots, x_n$ are observed values that we model as i.i.d. draws from
a distribution with density (or mass function) $f(x; \theta)$ that depends on a
parameter $\theta$. The **likelihood** of $\theta$ is

$$L(\theta) = \prod_{i=1}^n f(x_i; \theta),$$

and the **log-likelihood** is $\ell(\theta) = \sum_{i=1}^n \log f(x_i; \theta)$.
The **maximum likelihood estimate** $\hat\theta$ is the value of $\theta$ that
maximizes $L$, equivalently $\ell$.

The likelihood scores each candidate parameter by how probable the observed
values would be under it, and the estimate is the candidate that makes the data
least surprising. Taking logarithms turns the product into a sum and does not
move the maximum. For $N(\mu, \sigma^2)$ the maximum is at the sample mean
$\hat\mu = \bar x$ and at $\hat\sigma^2 = \frac{1}{n}\sum_i (x_i - \bar x)^2$,
with divisor $n$ rather than $n - 1$. For $\mathrm{Poisson}(\lambda)$ it is
$\hat\lambda = \bar x$. For a $\mathrm{Lognormal}$ it is the Normal estimate
computed on the logarithms $\log x_i$. When no closed form exists, as for the
shape of a Gamma, the maximum is found numerically.

![The log-likelihood of a Normal mean peaks at the sample mean](assets/theory/likelihood.png)

See [Maximum likelihood estimation](https://en.wikipedia.org/wiki/Maximum_likelihood_estimation)
and [Maximum Likelihood, MathWorld](https://mathworld.wolfram.com/MaximumLikelihood.html).

Related pages: [Fitting distributions to data](fitting-data.md).

### Method of moments

The **method of moments** picks the parameters for which the distribution's
mean and variance equal the sample's: it solves $E[X] = \bar x$ and
$\operatorname{Var}(X) = \frac{1}{n}\sum_i (x_i - \bar x)^2$ for the parameters.
For $\mathrm{Gamma}(k, \theta)$ these are $k\theta = \bar x$ and
$k\theta^2 = s^2$, so $k = \bar x^2 / s^2$ and $\theta = s^2 / \bar x$, where
$s^2$ is the sample variance.

It needs only a mean and a variance, so it also works from a report that gives
those two numbers and no data. By the law of large numbers the sample moments
approach the true ones, so the estimate approaches the true parameters. It
generally differs from the maximum likelihood estimate, and it can fail: a Beta
needs a variance below $m(1 - m)$ for mean $m$.

See [Method of moments](https://en.wikipedia.org/wiki/Method_of_moments_(statistics)).

Related pages: [Gamma](which-distribution.md#gamma), [Beta](which-distribution.md#beta).

### Matching quantiles

Two quantiles $q_1 = Q(p_1)$ and $q_2 = Q(p_2)$ of a distribution with two
parameters usually determine both. For a location-scale family with standard
quantile function $Q_0$ and parameters $\mu$ and $\sigma$, the quantile function
is $Q(p) = \mu + \sigma Q_0(p)$, so

$$\sigma = \frac{q_2 - q_1}{Q_0(p_2) - Q_0(p_1)}, \qquad \mu = q_1 - \sigma Q_0(p_1).$$

A Lognormal is a Normal on the logarithm, so the same formulas apply to
$\log q_1$ and $\log q_2$. For a Gamma the ratio $q_1 / q_2$ depends only on the
shape, which is found numerically, and either quantile then fixes the scale.

This is how a distribution is built from a published range, such as the 10th
and 90th percentile of household income.

See [Quantile function](https://en.wikipedia.org/wiki/Quantile_function) and
[Location–scale family](https://en.wikipedia.org/wiki/Location%E2%80%93scale_family).

Related pages: [Fitting distributions to data](fitting-data.md#summary-information-instead-of-data).

### Grouped data

Sometimes only the number $c_j$ of observations in each range $[a_{j-1}, a_j)$
is known, such as households per income bracket, and the last range may be
open-ended. The probability of range $j$ under parameter $\theta$ is
$F(a_j; \theta) - F(a_{j-1}; \theta)$, with $F(\infty; \theta) = 1$, and the
log-likelihood of the counts is

$$\ell(\theta) = \sum_j c_j \log\big(F(a_j; \theta) - F(a_{j-1}; \theta)\big).$$

Maximizing it is maximum likelihood on the counts. Since only the cumulative
distribution function enters, an open top range needs no upper edge.

See [Grouped data](https://en.wikipedia.org/wiki/Data_binning) and
[Maximum likelihood estimation](https://en.wikipedia.org/wiki/Maximum_likelihood_estimation).

Related pages: [Fitting distributions to data](fitting-data.md#counts-per-bracket).

### Fitting a mixture

A [mixture](https://en.wikipedia.org/wiki/Mixture_distribution) has the density or
mass function $f(x) = \sum_k w_k f_k(x; \theta_k)$. Its likelihood has no
closed-form maximum, because which component produced each observation is unknown.
**Expectation-maximization** alternates two steps, and neither lowers the
likelihood. First, each observation $x_i$ gets a share in each component,

$$
r_{ik} = \frac{w_k f_k(x_i; \theta_k)}{f(x_i)}.
$$

Then each weight becomes the average share, $w_k = \frac1n \sum_i r_{ik}$, and each
$\theta_k$ the maximum likelihood estimate from the observations weighted by their
shares. For counts, $f_k$ is a mass function, and the steps are the same.

The rounds climb to a local maximum, which depends on where they start, so it helps
to start from several splits of the data and keep the most likely result. A
continuous component can also shrink onto a single value, where its density, and
with it the likelihood, grows without limit. Such a solution describes one
observation rather than a cluster, and is rejected. See
[Expectation-maximization algorithm](https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm).

### Goodness of fit

The **empirical cumulative distribution function** of $x_1, \dots, x_n$ is
$\hat F(x) = \frac{1}{n}\,\#\lbrace i : x_i \le x \rbrace$, the share of the data at most $x$. The
**Kolmogorov–Smirnov statistic** of a fitted cdf $F$ is

$$D = \sup_x \big|\hat F(x) - F(x)\big|,$$

the largest vertical gap between the two curves. It lies between $0$ and $1$.

A small $D$ says the fitted distribution follows the data. If the data really
are i.i.d. draws from $F$, then $\sqrt n\,D$ has a limiting distribution that does not
depend on $F$, so $D$ is typically of order $1/\sqrt n$. When the parameters
are estimated from the same data the gap is smaller than for a fixed $F$, so
a value much larger than $1/\sqrt n$ is a sign that another family may suit the
data better.

![The Kolmogorov–Smirnov statistic is the largest gap between the data's cdf and the fitted cdf](assets/theory/ks-statistic.png)

See [Kolmogorov–Smirnov test](https://en.wikipedia.org/wiki/Kolmogorov%E2%80%93Smirnov_test) and
[Kolmogorov-Smirnov Test, MathWorld](https://mathworld.wolfram.com/Kolmogorov-SmirnovTest.html).

Related pages: [Fitting distributions to data](fitting-data.md).

### Comparing models: AIC

A family with more parameters can always match the data at least as well as one
with fewer, so the maximized log-likelihood $\ell(\hat\theta)$ alone favors the
richer family even when it has only learned the noise. The **Akaike information
criterion** corrects for this:

$$\mathrm{AIC} = 2k - 2\ell(\hat\theta),$$

where $k$ is the number of fitted parameters. Lower is better, and only
differences between candidates matter, not the value itself. AIC estimates how
well each fitted model would predict new data from the same source, up to a
constant shared by all candidates. Fitting and scoring on the same data is
optimistic, and the $2k$ term is the correction for that. A difference of
about $2$ or less is weak evidence for either family, and $10$ or more is strong.

Ranking by $\ell(\hat\theta)$ alone has no penalty, so it suits candidates with
the same number of parameters. Ranking by the Kolmogorov–Smirnov statistic
looks only at the largest gap between the curves and ignores both the number of
parameters and the rest of the likelihood; it shows how closely the fitted
curve follows the data. Three cautions apply. Candidates must be fitted to the
same data: a discrete family's mass function and a continuous family's
density are on different scales, so their likelihoods cannot be compared. For
small $n$ the corrected criterion $\mathrm{AIC} + \frac{2k(k+1)}{n-k-1}$ (AICc)
penalizes more heavily, and the library does not apply it. And AIC only ranks
the candidates: the winner may still fit badly, so check it with the
Kolmogorov–Smirnov statistic or a plot.

See [Akaike information criterion](https://en.wikipedia.org/wiki/Akaike_information_criterion) and
[Akaike Information Criterion, MathWorld](https://mathworld.wolfram.com/AkaikeInformationCriterion.html).

Related pages: [Fitting distributions to data](fitting-data.md#choosing-the-family).
