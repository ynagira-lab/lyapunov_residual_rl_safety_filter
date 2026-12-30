# Numerical Assessment of Lyapunov-Based Safety Filtering for Residual Reinforcement Learning

English | [日本語](README_JP.md)

## Abstract

This study applies a Lyapunov-based safety filter to residual reinforcement learning (RL) for a nonlinear discrete-time system and numerically assesses its contribution to the region of stability assessment using finite samples. To distinguish the effect of changing the assessment function from that of changing the control policy, we first compare quadratic and neural Lyapunov functions under a fixed residual RL policy. We then fix the resulting neural function and compare three policies—LQR, residual RL, and safety-filtered residual RL—using the same evaluation procedure.

Under the fixed policy, replacing the quadratic function with the neural function increased the assessed area. With the neural function held fixed, however, safety filtering yielded only a small additional increase over residual RL. Based on these results, we discuss the effectiveness and limitations of the safety filter in terms of both the change in area and the need for input adjustment.

**Keywords:** Safe Reinforcement Learning, Residual Reinforcement Learning, Safety Filter, Neural Lyapunov Functions, Stability Assessment

## 1. Introduction

In learning-based control, a safety filter is one way to adjust control inputs to satisfy stability-related conditions while retaining the output of a learned policy. The extent of the resulting improvement, however, depends on the Lyapunov function and the learned control policy.

In the previous study, [Numerical Enlargement of Stability-Assessment Regions Using Neural Lyapunov Functions](https://github.com/ynagira-lab/neural_lyapunov), we investigated the numerical enlargement of stability-assessment regions through changes to the Lyapunov function for a fixed closed-loop system consisting of LQR and origin-corrected residual SAC. Because that study used a bounded search domain, the search boundary could limit the size of the assessed region. Here, we shift the focus to the contribution of the safety filter and make comparisons under conditions in which the evaluation level is determined by detected violations of the decrease condition rather than by the search boundary.

The central question of this study is as follows:

> **Given an appropriately designed Lyapunov function, to what extent can adjusting the residual input through a safety filter improve the stability-assessment region of residual RL, and under what conditions does this effect arise?**

We address this question in two stages:

1. Fix the residual RL policy and compare Lyapunov functions to examine the effect of the choice of assessment function.
2. Fix the Lyapunov function and compare control policies to analyze the additional contribution of the safety filter and the need for intervention.

Safe RL in this study refers to post-training safety filtering of a learned policy, rather than a proposed reinforcement learning algorithm that guarantees safety during training.

## 2. Problem Formulation

### 2.1 System and Control Policies

We consider the same two-dimensional nonlinear discrete-time system as in the previous study:

```math
x_{k+1}=Ax_k+Bu_k+d(x_k),
```

```math
A=\begin{pmatrix}1&0.1\\0&1\end{pmatrix},\qquad
B=\begin{pmatrix}0\\0.1\end{pmatrix},\qquad
d(x)=\begin{pmatrix}0\\0.02x_1^3\end{pmatrix}.
```

An LQR is designed for the linear part using $`Q=\mathrm{diag}(1,0.1)`$ and $`R=0.01`$. The resulting gain $`K=(7.60447174,\ 4.97764814)`$ is fixed throughout all comparisons. Since the LQR is designed using the linear model, it does not directly compensate for the nonlinear term $`d(x)`$. A residual input from a trained SAC policy is therefore added with the aim of improving control performance for the nonlinear system. Exact cancellation of the nonlinear term is not assumed.

Let $`\pi(x)`$ denote the learned SAC residual policy. With an origin correction and a multiplier $`\lambda`$, the control input is defined as

```math
r(x)=\pi(x)-\pi(0),\qquad
u_\lambda(x)=-Kx+\lambda r(x),\qquad
\lambda\in[0,1].
```

| Control policy | Residual multiplier |
|:--|:--|
| LQR | $`\lambda=0`$ |
| Residual RL | $`\lambda=1`$ |
| Residual RL with a safety filter | $`\lambda=\lambda^{\ast}(x)`$ |

The same residual SAC model, trained for 100,000 steps (seed 0), is used without retraining. The origin correction makes the origin an equilibrium (the residual multiplier is also feasible there under the safety filter). For a fixed state $`x`$, the next state is affine in $`\lambda`$:

```math
f_\lambda(x)=a(x)+\lambda b(x),\qquad
a(x)=(A-BK)x+d(x),\quad b(x)=Br(x).
```

This expression is used to compute the next state in the decrease condition in Section 2.2 and to derive the margin for a quadratic function as a convex quadratic in $`\lambda`$ in Section 4.2.

The system model is assumed to be known. Disturbances, model errors, saturation of the combined control input, and state constraints are outside the scope of this study.

### 2.2 Lyapunov Decrease Condition and Assessment Region

For a positive definite function $`V`$, define its sublevel set and the decrease-condition margin as

```math
\Omega_c(V)=\{x:V(x)\le c\},\qquad
m_V(x,\lambda)=V(f_\lambda(x))-V(x)+\alpha\|x\|_2^2,
\qquad \alpha=0.05.
```

In theory, if $`m_V(x,\lambda(x))\le0`$ holds at every point in a compact sublevel set and the closed-loop system is well defined, the set is positively invariant. Summing the decrease inequality over time gives $`\alpha\sum_{k=0}^{N-1}\|x_k\|_2^2\le V(x_0)`$, which implies convergence to the origin.

This study, in contrast, performs numerical assessment using finite samples. With the numerical tolerance $`\varepsilon=10^{-8}`$ and a search sample set $`\mathcal{S}`$, we define the minimum detected violation level and the evaluation level as

```math
\widehat c_{\mathrm{vio}}
=\min_{x\in\mathcal{S}:\,m_V(x,\lambda(x))>\varepsilon}V(x),
\qquad
c_{\mathrm{eval}}=0.99\widehat c_{\mathrm{vio}}
```

If no violation is detected, the upper limit is regarded as unidentified within the search domain. For the safety filter, a state is considered a violation point when none of the candidate multipliers described below is feasible.

We check the selected sublevel set for decrease-condition violations and one-step exits using separate validation points. Neither the minimum over finite samples nor the 0.99 factor guarantees that the conditions hold throughout the continuous region. We refer to this set as a *stability-assessment region*.

## 3. Lyapunov Function Design

Because the effectiveness of the safety filter depends on the choice of candidate function, we design the assessment function under a fixed residual RL policy rather than simply using the quadratic function obtained from the discrete algebraic Riccati equation (DARE).

### 3.1 Quadratic Function and Neural Correction

Let $`V_D(x)=x^\top P_Dx`$ denote the quadratic function derived from the DARE, and let $`q(x)=x^\top P_Qx`$ denote the quadratic function whose shape is numerically optimized (Optimized Quadratic). The DARE solution used for the LQR design in Section 2.1 is

```math
P_D\simeq
\begin{pmatrix}
6.54568563 & 1.31501574\\
1.31501574 & 0.72926639
\end{pmatrix}.
```

With $`\alpha=0.05`$ fixed, simply increasing the overall scale of $`P`$ changes the effective strictness of the decrease condition. To keep the overall scale of the quadratic functions the same and assess improvements due to shape, we impose

```math
P_Q\succ0,\qquad \det P_Q=\det P_D\simeq3.04428212
```

Under these conditions, we fix the residual RL policy and numerically search the shape parameters to increase the assessment area $`\pi c_{\mathrm{eval}}/\sqrt{\det P_Q}`$. The resulting matrix is given below (rounded values). Appendix A.1 explains the relationship between the determinant constraint and the decrease-rate parameter $`\alpha`$, as well as the shape parameterization.

```math
P_Q=
\begin{pmatrix}
11.07436487 & 1.67591225\\
1.67591225 & 0.52851464
\end{pmatrix}.
```

Next, we add a neural correction while preserving the local characteristics of this quadratic function near the origin:

```math
h_\theta(x)=g_\theta(x)-g_\theta(0)-J_{g_\theta}(0)x,
\qquad
V_\theta(x)=q(x)+h_\theta(x)^2.
```

Here, $`g_\theta:\mathbb{R}^2\to\mathbb{R}`$ is a fully connected 2–64–64–1 network with Tanh activations, and $`J_{g_\theta}(0)`$ is its Jacobian at the origin (the derivative with respect to the state, represented as a $`1\times2`$ row vector). Subtracting the constant and first-order terms of the network output at the origin ensures that $`h_\theta(0)=0`$ and $`\nabla h_\theta(0)=0`$. A Taylor expansion yields $`V_\theta(x)=q(x)+O(\|x\|^4)`$ (Appendix A.2). This construction preserves positive definiteness and the local quadratic structure by design. The structure itself, however, does not guarantee the decrease condition.

With residual RL fixed, the network and a training-level parameter are optimized using a loss that increases a smooth approximation of the area and penalizes positive decrease-condition margins within the set. After training, the network is frozen and the minimum violation level is searched for separately from training. The resulting quadratic and neural functions are then evaluated using the same final procedure.

### 3.2 Search Domain and Area Assessment

#### Determining the Evaluation Level Without a Direct Cap from the Search Boundary

To determine the evaluation level defined in Section 2.2, we place sample points in a finite search domain and compute the next state and the decrease-condition margin for the policy at each state $`x`$. We find the detected violation point with the smallest $`V(x)`$ and use 0.99 times its value as the evaluation level. We do not perform numerical evaluations with initial states outside the search domain.

In the previous study, a bounded search domain was specified and the selected sublevel set was required to lie within it. In that case, even when no violation was detected inside the domain, the evaluation level could not be increased once the search boundary was reached. The assessed area could therefore depend on the choice of search domain rather than on differences in the control policy or Lyapunov function. To avoid this effect, we check that **the detected violation point limits the evaluation level, while the search boundary does not**.

Specifically, using the quadratic function $`q(x)=x^\top P_Qx`$ shared by both candidate functions, we define the elliptical search domain

```math
\mathcal{D}_C=\{x:q(x)\le C\},\qquad C=900.
```

The value $`C=900`$ is a finite search limit used in the implementation of neural-function training and final evaluation, rather than a theoretically derived constant.

For the Optimized Quadratic and Neural functions, the definitions in Section 3.1 give

```math
V_Q(x)=q(x),\qquad
V_\theta(x)=q(x)+h_\theta(x)^2\ge q(x)
```

Thus, the inequality $`V(x)\ge q(x)`$ follows directly from the structure of both functions.

The question is whether the evaluation level can be determined without numerically examining states outside the search domain. If an outside violation point had a smaller $`V`$ value than the detected violation point, the evaluation level would have to be reduced further.

However, if the minimum violation level detected within the search domain satisfies $`\widehat c_{\mathrm{vio}}<C`$, then for any state outside the domain,

```math
x\notin\mathcal{D}_C
\ \Longrightarrow\
V(x)\ge q(x)>C>\widehat c_{\mathrm{vio}}>c_{\mathrm{eval}}.
```

This holds assuming a positive detected violation level. In other words, even if violation points exist outside the domain, their $`V`$ values are necessarily larger than the minimum detected violation level. They cannot affect the evaluation level or belong to the selected sublevel set $`\Omega_{c_{\mathrm{eval}}}(V)`$.

Consequently, the search boundary neither limits the evaluation level determined by the detected violation nor truncates the selected set. In the final comparisons, all detected violation levels were below 900 (the largest was 755.5830), satisfying this condition. If no violation is detected or this condition is not satisfied, measures such as increasing the search limit are needed. This argument rules out a direct limitation due to the search boundary; violation points between samples inside the domain may still exist.

#### Equal-Area Polar Sampling

We next search for violation points and compute the assessed area within the search domain. Rather than using a Cartesian grid, we transform the search domain into a circle and partition it into equal-area cells in polar coordinates. Uniformly discretizing the squared radius, rather than the radius itself, gives equal area weights.

Under the transformation $`z=P_Q^{1/2}x`$, we have $`q(x)=\|z\|^2`$, so $`\mathcal{D}_C`$ becomes a circle of radius $`\sqrt C`$ in the $`z`$ space. Let $`\eta=q(x)`$ be the squared radius and $`\varphi`$ the angle. Then

```math
x=P_Q^{-1/2}\sqrt{\eta}
\begin{pmatrix}\cos\varphi\\\sin\varphi\end{pmatrix},
\quad 0\le\eta\le C,\quad 0\le\varphi<2\pi.
```

When $`\eta`$ and $`\varphi`$ are each uniformly partitioned, all grid cells have equal area in the original state space (Appendix A.3). Thus, with $`N_{\mathrm{in}}`$ denoting the number of points in the selected set out of all $`N=N_\varphi N_\eta`$ points, the numerical estimate of the assessed area is

```math
\widehat A_V=\frac{N_{\mathrm{in}}}{N}
\frac{C\pi}{\sqrt{\det P_Q}}
```

#### Grids for Search, Area Estimation, and Validation

Missing a violation at a low $`V`$ value can result in overestimating the minimum detected violation level and hence the assessed area. We therefore progressively refine the search grids and perform additional searches near the origin and around candidate violation points. Furthermore, checking only the points used in the search makes missed violations difficult to detect. For final area estimation and in-set validation, we use a common grid whose sample positions are systematically shifted relative to the search grids.

| Purpose | Number of divisions (angle × $`\eta`$) | Number of samples |
|:--|--:|--:|
| Search 1 | 720 × 1000 | 720,000 |
| Search 2 | 1440 × 2000 | 2,880,000 |
| Search 3 | 2880 × 4000 | 11,520,000 |
| Final area estimation and in-set validation | 2880 × 4000 | 11,520,000 |

In addition to Searches 1–3, we use logarithmically spaced samples near the origin (2880 angles × 200 levels, $`\eta=10^{-16}`$ to 1) and local searches centered on candidate violation points, successively narrowing each coordinate range to $`\pm0.2`$, $`\pm0.02`$, and $`\pm0.002`$ around the candidate (201 × 201 points per candidate at each stage).

The evaluation procedure is as follows:

1. Take the smallest $`V`$ value among the violation points detected in Searches 1–3, the near-origin search, and the local searches. Set the evaluation level to 0.99 times that value.
2. Count the points satisfying $`V(x)\le c_{\mathrm{eval}}`$ on the final equal-area grid of 11,520,000 points (angular spacing of 0.125 degrees and $`\eta`$ spacing of 0.225), whose sample positions are shifted relative to the search grid, and compute the area $`\widehat A_V`$.
3. On the same final grid, check the decrease condition and one-step exits at points belonging to the selected set. Additional near-origin grid points and the origin itself are also checked, but these supplementary points are excluded from area estimation.

The final grid is shared by area estimation and in-set validation; it is not randomly split between the two tasks. Appendix A.3 defines the sample positions of the search and final grids.

## 4. Lyapunov-Based Safety Filter

### 4.1 Maximum Admissible Residual Multiplier

At state $`x`$, define the set of multipliers satisfying the decrease condition with the numerical tolerance as

```math
\Lambda_V(x)=\{\lambda\in[0,1]:m_V(x,\lambda)\le\varepsilon\}
```

When this set is nonempty, the safety filter selects the largest admissible multiplier to retain as much of the learned residual input as possible:

```math
\lambda^{\ast}(x)=\max\Lambda_V(x),\qquad
u_{\mathrm{SF}}(x)=-Kx+\lambda^{\ast}(x)r(x).
```

An important consequence is that states can be classified into three categories:

| State category | Condition | Interpretation of filtering |
|:--|:--|:--|
| Full residual input admissible | $`1\in\Lambda_V(x)`$ | $`\lambda^{\ast}(x)=1`$; no adjustment required |
| Recoverable by adjustment | $`1\notin\Lambda_V(x)`$, $`\Lambda_V(x)\ne\varnothing`$ | Adjust the residual to satisfy the decrease condition |
| Infeasible | $`\Lambda_V(x)=\varnothing`$ | The decrease condition cannot be satisfied within this interpolation range |

LQR ($`\lambda=0`$) does not necessarily satisfy the condition at every state. In an infeasible case, switching to LQR cannot automatically be regarded as a safe fallback.

Fig. 1 illustrates the control structure. The safety filter uses the known model to predict the next state for candidate multipliers and determines the residual multiplier based on checks of the decrease condition. The diagram shows how an input is generated when a feasible candidate exists; it does not assume that a guaranteed alternative input is available in an infeasible case.

```mermaid
flowchart LR
    X["Current state x"] --> LQR["Baseline LQR: −Kx"]
    X --> RL["Frozen residual SAC: r(x)"]
    X --> PRED
    LQR --> PRED
    RL --> PRED
    LQR --> SUM(("＋"))
    RL --> MUL["Scale residual"]
    subgraph FILTER["Lyapunov-based safety filter"]
        direction TB
        PRED["Predict fλ(x) for candidate λ"] --> CHECK["Evaluate margin mV(x, λ)"]
        CHECK --> CHOOSE{"Any feasible candidate?"}
        CHOOSE -->|Yes| MAX["Select largest feasible λ"]
        CHOOSE -->|No| FAIL["Report infeasibility"]
    end
    MAX -->|λ*| MUL
    MUL --> SUM
    SUM -->|u_SF| PLANT["Nonlinear system"]
    PLANT -->|Next state| X
    classDef filt fill:#e7f0fa,stroke:#2366a2,color:#17212b
    class PRED,CHECK,CHOOSE,MAX filt
```

*Fig. 1. Residual RL with a Lyapunov-based safety filter. The LQR gain and learned residual policy remain fixed; only the residual multiplier is adjusted.*

This classification shows that a safety filter is not a mechanism that always improves the control input. Instead, it acts at states where the original policy does not satisfy the condition, provided that an input adjustment capable of restoring the condition exists.

### 4.2 Computation of Admissible Multipliers

For a quadratic function, the affine structure of the next state makes the margin a convex quadratic in $`\lambda`$:

```math
m_q(x,\lambda)
=(b^\top P_Qb)\lambda^2+2a^\top P_Qb\,\lambda
+a^\top P_Qa-x^\top P_Qx+\alpha\|x\|^2.
```

The admissible multiplier set is therefore either empty or a closed interval, and its maximum over continuous multipliers can be obtained analytically.

For a neural function, on the other hand, the margin cannot generally be assumed to be convex or monotonic. We discretize the multiplier, search in descending order from $`\lambda=1`$, and select the first candidate satisfying the condition. The final results use the candidate set $`\mathcal{L}_\delta=\{0,0.001,\ldots,1\}`$ (1001 points). That is, the numerical implementation searches for the maximum of the admissible set $`\Lambda_V(x)\cap\mathcal{L}_\delta`$. Narrow feasible intervals between discrete candidates may be missed; therefore, the following results do not guarantee an optimal solution over continuous multipliers.

## 5. Numerical Results

### 5.1 Contribution of the Assessment Function (Fixed Residual RL)

We apply the same final evaluation procedure to the Optimized Quadratic and Neural functions under the same residual RL policy.

| Metric | Optimized Quadratic | Neural |
|:--|--:|--:|
| Evaluation level $`c_{\mathrm{eval}}`$ | 399.2634 | 746.6740 |
| Assessed area $`\widehat A_V`$ | 719.0984 | 1018.9251 |

For both functions, no margins exceeding the numerical tolerance or one-step exits were detected at the separate validation points within the selected sets. Including the supplementary validation grid near the origin, each function had 6,218 strictly positive margins, but the maximum margin was approximately $`2.26\times10^{-14}`$, well below the numerical tolerance of $`10^{-8}`$.

![Fixed residual RL: optimized quadratic and neural sublevel comparison](figures/lyapunov_comparison.png)

*Fig. 2. Sampled stability-assessment regions for the optimized quadratic and neural Lyapunov functions under the same fixed residual RL policy. Contours correspond to their respective evaluation levels; crosses denote the detected minimum-violation states.*

The neural correction increased the assessed area by **41.69%**. Since the policy is fixed, the closed-loop dynamics have not changed. The enlargement is due to the change in the assessment function and does not represent an enlargement of the actual region of attraction.

The quadratic function $`q(x)=x^\top P_Qx`$ defined in Section 3.1 is the Optimized Quadratic function itself. The Neural function adds a nonnegative neural correction, $`V_\theta(x)=q(x)+h_\theta(x)^2`$.

Consequently, at the same level $`c`$,

```math
\Omega_c(V_\theta)\subseteq\Omega_c(q)
```

In practice, however, the evaluation levels differ between the functions: 399.2634 for Optimized Quadratic and 746.6740 for Neural. The area increase arises not because the neural sublevel set is larger at the same level, but because a higher evaluation level can be selected, resulting in a larger sublevel set.

### 5.2 Contribution of the Control Policy (Fixed Neural Function)

With the above neural function fixed, we compare LQR, residual RL, and the safety filter using the same evaluation procedure.

| Metric | LQR ($`\lambda=0`$) | Residual RL ($`\lambda=1`$) | Safety Filter ($`\lambda=\lambda^{\ast}(x)`$) |
|:--|--:|--:|--:|
| Minimum detected violation level $`\widehat c_{\mathrm{vio}}`$ | 747.3023 | 754.2161 | 755.5830 |
| Evaluation level $`c_{\mathrm{eval}}`$ | 739.8293 | 746.6740 | 748.0271 |
| Assessed area $`\widehat A_V`$ | 1009.6981 | 1018.9251 | 1020.7437 |
| Area change (relative to the preceding policy) | — | +0.914% | +0.178% |
| In-set points exceeding tolerance | 0 | 0 | 0 |
| One-step exit points | 0 | 0 | 0 |
| SF interventions at in-set validation points | — | — | 0 |

![Comparison of LQR, Residual RL, and safety-filtered Residual RL](figures/policy_comparison.png)

*Fig. 3. Stability-assessment regions under LQR, residual RL, and residual RL with safety filtering using the same frozen neural Lyapunov function. The local detail is drawn by evaluating the function on a fine plotting grid; reported areas are obtained from the original validation CSV. The different contours reflect the selected evaluation levels, not a demonstrated enlargement of the actual region of attraction.*

During the search for minimum violation levels, the safety filter was found to restore the decrease condition at some states where residual RL violated it. For example, at the minimum detected violation point of RL, $`x^{\ast}=(-6.090609,\,-0.057156)^\top`$, changing the residual multiplier from 1 to 0.999 satisfies the numerical decrease condition (see Section 6.2). The minimum detected violation level of the safety filter was higher than that of residual RL, leading to a higher evaluation level determined using the 0.99 factor. The resulting assessed area increased by **0.178%**.

At the separate validation points in the selected safety-filter set, however, all residual multipliers were 1, and no need for input adjustment was observed. In Section 6.3, we distinguish recovery of detected violations during the search from intervention within the selected set.

## 6. Discussion

### 6.1 Conditions for Improvement by a Safety Filter

For the same Lyapunov function, define the set of states at which the original residual RL policy satisfies the numerical decrease condition as

```math
\mathcal{F}_{\mathrm{RL}}=\{x:m_V(x,1)\le\varepsilon\}
```

and the set of states at which the safety filter is feasible as

```math
\mathcal{F}_{\mathrm{SF}}=\{x:\Lambda_V(x)\ne\varnothing\}
```

Since the multiplier 1 is available, $`\mathcal{F}_{\mathrm{RL}}\subseteq\mathcal{F}_{\mathrm{SF}}`$. In the numerical search, $`\Lambda_V(x)`$ is replaced with $`\Lambda_V(x)\cap\mathcal{L}_\delta`$, but the same inclusion holds because the candidate set contains 1.

The states at which the filter can restore the condition are represented by the set difference

```math
\mathcal{C}=\mathcal{F}_{\mathrm{SF}}\setminus\mathcal{F}_{\mathrm{RL}}
```

When the same search samples are used, the violation set of the safety filter is contained in that of residual RL. Therefore, if violations are detected for both policies, their minimum detected violation levels satisfy $`\widehat c_{\mathrm{SF,vio}}\ge\widehat c_{\mathrm{RL,vio}}`$.

However, the existence of $`\mathcal{C}`$ does not imply a large increase in the assessed area of the sublevel set. In our evaluation, where the minimum violation level determines the upper limit of the sublevel set, what matters is whether the low-$`V`$ violations that limit the original policy can be corrected and whether uncorrectable states remain at slightly higher levels.

It is therefore important to distinguish the following when assessing the effect of a safety filter:

- The extent of the region over which the original policy satisfies the decrease condition.
- Which violations can be recovered by changing the residual multiplier.
- The Lyapunov levels at which states that cannot be recovered by the filter occur.

When the original policy already satisfies the condition over a wide region, or when violations that limit the assessment region cannot be recovered by changing the multiplier, the additional effect of the safety filter may be small.

### 6.2 Recoverability at Minimum Detected Violation Points

To examine these differences concretely, let $`x_j^{\ast}`$ be the minimum detected violation point for policy $`j`$ (LQR, RL, or SF). We compare the following margins around each point:

```math
m_{V_\theta}(s x_j^{\ast},\lambda),\qquad
s\in\{0.99,1,1.01\},\quad \lambda\in\mathcal{L}_\delta.
```

Here, $`s`$ scales the state coordinates of the detected point; it is neither the residual multiplier $`\lambda`$ nor a scaling factor for the evaluation level $`c`$. Each panel corresponds to the neighborhood of a different detected point.

![Lyapunov margin versus residual multiplier at detected limiting points](figures/lambda_margin.png)

*Fig. 4. Lyapunov decrease margins over the sampled residual multipliers in the vicinity of each detected limiting point. The bottom panels detail the residual RL and safety-filter limiting points at $`s=1`$ near $`\lambda=1`$. The horizontal threshold is the numerical tolerance $`10^{-8}`$ (visually near zero).*

Although theoretically $`m_V>0`$ constitutes a violation of the decrease condition, the numerical evaluation classifies a point as a violation when $`m_V>\varepsilon=10^{-8}`$. Thus, $`0<m_V\le\varepsilon`$ is numerically admissible.

In particular, the results at $`s=1`$, corresponding to the detected violation points themselves, are as follows.

| Metric | Minimum detected RL violation point | Minimum detected SF violation point |
|:--|--:|--:|
| $`x_1^{\ast}`$ | −6.090609 | 6.141530 |
| $`x_2^{\ast}`$ | −0.057156 | 0.149557 |
| $`V_\theta(x^{\ast})`$ | 754.2161 | 755.5830 |
| $`m_{V_\theta}(x^{\ast},0.999)`$ | $`-1.759\times10^{-3}`$ | $`+1.734\times10^{-3}`$ |
| $`m_{V_\theta}(x^{\ast},1)`$ | $`+2.438\times10^{-5}`$ | $`+1.624\times10^{-5}`$ |
| Largest admissible candidate multiplier | 0.999 | None |

At the RL violation point, the margin exceeds the numerical tolerance at $`\lambda=1`$, whereas the decrease condition can be restored at $`\lambda=0.999`$ (a 0.1% reduction in the residual multiplier). This provides a concrete example of effective input adjustment by the safety filter within the search domain. At the SF violation point, examining all 1001 candidate multipliers yields no margin at or below the tolerance. The smallest margin is approximately $`1.624\times10^{-5}`$ at $`\lambda=1`$. The latter state is therefore infeasible under this discrete search.

These results show that the detected residual RL violation can be recovered, but an unrecoverable state remains at a slightly higher Lyapunov level. Accordingly, the increase in the detected violation level was small.

### 6.3 Recovery During Search and Intervention Within the Selected Set

Because residual RL and the safety filter use the same neural Lyapunov function, their sublevel sets have identical shapes and areas at the same evaluation level. The area difference in this study arises from the higher minimum violation level detected for the safety filter, which in turn results in a higher evaluation level.

The relationship between the minimum detected violation levels and their corresponding evaluation levels, obtained using the 0.99 factor, is

```math
\underbrace{746.6740}_{c_{\mathrm{RL,eval}}}
<
\underbrace{748.0271}_{c_{\mathrm{SF,eval}}}
<
\underbrace{754.2161}_{\widehat c_{\mathrm{RL,vio}}}
<
\underbrace{755.5830}_{\widehat c_{\mathrm{SF,vio}}}.
```

During search, recovery at the minimum detected violation point of residual RL was confirmed using the multiplier 0.999. However, the selected SF level of 748.0271, obtained using the 0.99 factor, is below the minimum detected RL violation level of 754.2161. The recoverable violation point itself is therefore not included in the selected SF set.

At all separate validation points within the selected SF set, $`\lambda^{\ast}(x)=1`$, so the control inputs and next states under RL and SF were identical. Restricted to those validation points, using the SF evaluation level of 748.0271 for RL would yield the same numerical results for the decrease condition and one-step exits. This follows from the equality of the inputs, not from an additional RL evaluation.

These results show that the safety filter restored a violation of the decrease condition by adjusting the residual input and increased the assessed area by 0.178%. At the validation points within the selected set, the residual multiplier remained 1 throughout, preserving the output of the learned policy. Together, these observations illustrate the role of the safety filter: retaining the original policy as far as possible while restoring the decrease condition at states where adjustment is needed and feasible.

From an engineering perspective, improving the effectiveness of safety filtering requires considering the design of the Lyapunov function, the extent over which the original policy satisfies the decrease condition without input adjustment, and the extent over which violations can be recovered by adjusting the input.

## 7. Conclusion and Future Work

This study numerically assessed the contribution of Lyapunov-based safety filtering to residual RL, distinguishing it from the enlargement achieved by changing the assessment function. Under a fixed policy, the neural correction increased the assessed area by 41.69%. With the neural function fixed, the safety filter restored the decrease condition at the minimum detected residual RL violation point, while the additional increase in assessed area was limited to 0.178%. At separate validation points in the set selected using 0.99 times the minimum detected violation level, the original residual RL input satisfied the conditions without adjustment.

The main insight is that the effectiveness of a safety filter should be evaluated not only in terms of area changes, but also in terms of **the extent over which the original policy satisfies the decrease condition without input adjustment, whether violations can be recovered, where unrecoverable states occur, and whether intervention is necessary within the selected set**.

Future work includes:

- Extending finite-sample assessment to guarantees of decrease, positive invariance, stability, and recursive feasibility over continuous state spaces. The present evaluation uses a tolerance of $`10^{-8}`$, and a maximum margin of approximately $`2.26\times10^{-14}`$ was recorded for RL and SF using the Neural function. These results must therefore be distinguished from verification of the exact decrease inequality.
- Evaluating other nonlinear systems, training seeds, and candidate functions to examine the generality and robustness of the findings.
- Assessing sensitivity to multiplier discretization, actual control-input constraints, model errors, transient responses, control costs, and computation time on real hardware.
- Evaluating sensitivity to the margin used in selecting the evaluation level, intervention frequency along actual trajectories, and the area of recoverable states over the entire search domain.

## Reproduction

This repository includes the evaluation code ([src/](src/)), trained models ([models/](models/)), reference CSV files ([results/reference/](results/reference/)), and figures ([figures/](figures/)).

See [requirements.txt](requirements.txt) for dependencies. From the repository root, run the following commands to recompute the final comparisons with the fixed models and regenerate the figures from the reference data:

```bash
python src/validate_neural_lyapunov.py
python src/evaluate_safety_filter.py
python src/plot_figures.py
```

Retraining is not required to reproduce the final comparisons. Recomputed results are saved under `results/recomputed/`, separate from the reference CSV files. See [REPRODUCE.md](REPRODUCE.md) (Japanese) for details on quick checks, retraining, plotting recomputed results, and reproduction verification.

## Appendix A. Mathematical Details

### A.1 Scaling, Determinant, and Decrease Rate of Quadratic Functions

For a quadratic function $`V_P(x)=x^\top Px`$ and the next state $`f_\lambda(x)`$, the exact decrease condition with a constant $`\alpha>0`$ is

```math
\Delta V_P(x,\lambda)+\alpha\|x\|^2\le0,\qquad
\Delta V_P=V_P(f_\lambda(x))-V_P(x)
```

If $`P`$ is scaled uniformly to $`sP`$ for $`s>0`$, both its function values and their differences are multiplied by $`s`$:

```math
\Delta V_{sP}+\alpha\|x\|^2\le0
\quad\Longleftrightarrow\quad
\Delta V_P+\frac{\alpha}{s}\|x\|^2\le0.
```

Thus, increasing $`s`$ while keeping $`\alpha`$ fixed is equivalent to relaxing the required decrease rate for the original function to $`\alpha/s`$. With the numerical tolerance, the condition similarly becomes

```math
m_{sP}(x,\lambda)\le\varepsilon
\quad\Longleftrightarrow\quad
\Delta V_P+\frac{\alpha}{s}\|x\|^2\le\frac{\varepsilon}{s}
```

For the sublevel sets of a quadratic function, scaling the level simultaneously to $`sc`$ gives $`\Omega_{sc}(sV_P)=\Omega_c(V_P)`$. Hence, uniform scaling alone does not improve the geometric shape. However, it may change the admissible level in an evaluation based on a fixed decrease rate.

In two dimensions, $`\det(sP)=s^2\det P`$. Imposing $`\det P=\det P_D`$ therefore excludes uniform scaling and keeps the geometric mean of the eigenvalues fixed. This does not require the eigenvalues in all directions to be equal; the shape and orientation of the ellipse can still change.

In the numerical shape search, we use the rotation matrix

```math
R_\phi=
\begin{pmatrix}
\cos\phi&-\sin\phi\\
\sin\phi&\cos\phi
\end{pmatrix}
```

and parameterize $`P`$ as

```math
P(\rho,\phi)=\sqrt{\det P_D}\,
R_\phi
\begin{pmatrix}e^\rho&0\\0&e^{-\rho}\end{pmatrix}
R_\phi^\top
```

This structure satisfies $`P\succ0`$ and $`\det P=\det P_D`$. The values selected by the numerical search in this study were $`\rho=1.8712`$ and $`\phi=8.816^\circ`$. The designed LQR gain remains unchanged; only the quadratic assessment function is modified.

### A.2 Jacobian at the Origin and Neural Correction

Define the Jacobian of the network $`g_\theta:\mathbb{R}^2\to\mathbb{R}`$ as

```math
J_{g_\theta}(0)=
\begin{pmatrix}
\left.\dfrac{\partial g_\theta}{\partial x_1}\right|_{x=0} &
\left.\dfrac{\partial g_\theta}{\partial x_2}\right|_{x=0}
\end{pmatrix}
```

For a smooth network using Tanh activations, the Taylor expansion around the origin is

```math
g_\theta(x)=g_\theta(0)+J_{g_\theta}(0)x+O(\|x\|^2)
```

Here, $`g_\theta(0)`$ is the constant term and $`J_{g_\theta}(0)x`$ is the first-order term. Removing these terms yields $`h_\theta(x)=O(\|x\|^2)`$, whose square is $`O(\|x\|^4)`$.

Consequently,

```math
V_\theta(x)=x^\top P_Qx+O(\|x\|^4),\qquad
\nabla^2 V_\theta(0)=2P_Q
```

This allows a nonlinear correction to be added without changing the local quadratic characteristics near the origin. Positive definiteness is also ensured by construction, since $`V_\theta(x)\ge q(x)>0`$ for $`x\ne0`$. These are properties of the candidate function; they do not imply that the decrease condition automatically holds for the closed-loop system.

### A.3 Principle of the Equal-Area Grid

Let $`(r,\varphi)`$ be the polar coordinates in the transformed space $`z=P_Q^{1/2}x`$. The two-dimensional area element is $`dA_z=r\,dr\,d\varphi`$. With $`\eta=r^2`$, we have $`r\,dr=d\eta/2`$. Accounting for the area scaling of the linear transformation $`x=P_Q^{-1/2}z`$ gives

```math
dA_x=\frac{1}{2\sqrt{\det P_Q}}\,d\eta\,d\varphi.
```

Therefore, uniform discretization of $`\eta`$ and $`\varphi`$ gives equal-area grid cells. The area of the search domain, obtained by integrating over $`0\le\eta\le C`$ and $`0\le\varphi<2\pi`$, is $`C\pi/\sqrt{\det P_Q}`$.

The equal-area grid in the numerical implementation uses, for integers $`i=0,\ldots,N_\eta-1`$ and $`j=0,\ldots,N_\varphi-1`$,

```math
\eta_i=(i+p)\frac{C}{N_\eta},\qquad
\varphi_j=(j+p)\frac{2\pi}{N_\varphi}
```

The search uses $`p=0.5`$, corresponding to cell centers, while the separate final validation grid uses $`p=0.23`$ to avoid reusing the same sample points. Supplementary logarithmically spaced samples near the origin and local searches are excluded from the equal-area calculation.
