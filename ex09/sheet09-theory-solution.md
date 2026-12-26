# Exercise Sheet 9 (theory part): unsolved

*Machine Learning for Data Science, Winter Semester 2026/27
Prof. Dr.-Ing. Gerhard Wunder, Freie Universität Berlin*

---

## Exercise 1: Maximum-Likelihood Estimation (5 + 5 + 5 + 5 P)

We consider the problem of estimating, using the maximum-likelihood approach, the parameters $\lambda, \eta > 0$ of the probability distribution

$$
p(x, y) = \lambda\eta\, e^{-\lambda x - \eta y}
$$

supported on $\mathbb{R}_+^2$. We consider a dataset $\mathcal{D} = ((x_1, y_1), \dots, (x_N, y_N))$ composed of $N$ independent draws from this distribution.

**(a)** Show that $x$ and $y$ are independent.

*Hint:* try to factor $p(x,y)$ into a function of $x$ alone times a function of $y$ alone, each of which is a valid density on $\mathbb{R}_+$.

**Answer:**

**(b)** Derive a maximum likelihood estimator of the parameter $\lambda$ based on $\mathcal{D}$.

*Hint:* write the log-likelihood $J = \sum_k \log p(x_k, y_k)$ in terms of the sample means $\bar{x} = \frac1N\sum_k x_k$ and $\bar{y} = \frac1N\sum_k y_k$, then set $\partial J/\partial\lambda = 0$.

**Answer:**

**(c)** Derive a maximum likelihood estimator of the parameter $\lambda$ based on $\mathcal{D}$ subject to $\eta = 1/\lambda$.

**Answer:**

**(d)** Derive a maximum likelihood estimator of the parameter $\lambda$ based on $\mathcal{D}$ subject to $\eta = 1 - \lambda$.

*Hint:* the stationarity condition becomes a quadratic equation in $\lambda$. Remember that both $\lambda$ and $\eta = 1-\lambda$ must be positive.

**Answer:**

---

## Exercise 2: Maximum Likelihood vs. Bayes (5 + 10 + 15 P)

An unfair coin is tossed seven times and the event (head or tail) is recorded at each iteration. The observed sequence of events is

$$
\mathcal{D} = (x_1, x_2, \dots, x_7) = (\text{head}, \text{head}, \text{tail}, \text{tail}, \text{head}, \text{head}, \text{head}).
$$

We assume that all tosses $x_1, x_2, \dots$ have been generated independently following the Bernoulli probability distribution

$$
P(x \mid \theta) = \begin{cases} \theta & \text{if } x = \text{head} \\ 1 - \theta & \text{if } x = \text{tail}, \end{cases}
$$

where $\theta \in [0, 1]$ is an unknown parameter.

**(a)** State the likelihood function $P(\mathcal{D} \mid \theta)$, which depends on the parameter $\theta$.

**Answer:**

**(b)** Compute the maximum likelihood solution $\hat\theta$, and evaluate for this parameter the probability that the next two tosses are "head", that is, evaluate $P(x_8 = \text{head}, x_9 = \text{head} \mid \hat\theta)$.

**Answer:**

**(c)** We now adopt a Bayesian view on this problem, where we assume a prior distribution for the parameter $\theta$ defined as

$$
p(\theta) = \begin{cases} 1 & \text{if } 0 \le \theta \le 1 \\ 0 & \text{else.} \end{cases}
$$

Compute the posterior distribution $p(\theta \mid \mathcal{D})$, and evaluate the probability that the next two tosses are head, that is,

$$
\int P(x_8 = \text{head}, x_9 = \text{head} \mid \theta)\, p(\theta \mid \mathcal{D})\, d\theta.
$$

*Hint:* use the Beta integral $\int_0^1 \theta^a (1-\theta)^b\, d\theta = \dfrac{a!\, b!}{(a+b+1)!}$.

**Answer:**
