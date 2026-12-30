# Residual RLに対するLyapunovベースのSafety Filterの数値評価

**Numerical Assessment of Lyapunov-Based Safety Filtering for Residual Reinforcement Learning**

[English](README.md) | 日本語

## Abstract

本検討では、非線形離散時間システムに対するResidual RLにLyapunovベースのSafety Filterを適用し、安定性評価領域に対するその寄与を有限サンプルに基づいて数値評価する。評価関数の変更と制御方策の変更による効果を区別するため、まず固定されたResidual RL方策に対して二次形式およびニューラルLyapunov関数を比較する。次に、得られたニューラル関数を固定し、LQR、Residual RL、Safety Filterの三方策を同じ評価手順で比較する。

固定方策における評価面積は、二次形式からニューラル関数への変更によって拡大した。一方、ニューラル関数を固定した比較では、Safety FilterによるResidual RLからの評価面積の増加量はわずかであった。この結果をもとに、Safety Filterの効果とその限界を、面積の変化および入力調整の必要性の両面から議論する。

**Keywords:** Safe Reinforcement Learning, Residual Reinforcement Learning, Safety Filter, Neural Lyapunov Functions, Stability Assessment

## 1. Introduction

学習ベース制御において、学習済み方策の出力を活用しながら、安定性のための条件を満たすよう入力を調整する方法の一つにSafety Filterがある。しかし、対象システムにSafety Filterを導入しても、改善の程度は用いるLyapunov関数や学習済み制御方策によって異なる。

前回の公開資料 [Numerical Enlargement of Stability-Assessment Regions Using Neural Lyapunov Functions](https://github.com/ynagira-lab/neural_lyapunov) では、LQRと原点補正済みResidual SACからなる固定閉ループ系に対し、Lyapunov関数の変更による数値的な安定性評価領域の拡大を検討した。前回は有界な探索領域内で評価していたため、探索境界が評価領域の大きさを制限し得た。本検討では、Safety Filterの寄与を評価することに焦点を移し、探索境界ではなく検出された減少条件違反点によって評価レベルが決まる条件で比較する。

本検討の主たる問いは次のとおりである。

> **Lyapunov関数を適切に設計したうえで、Safety Filterによる残差入力の調整は、Residual RLの安定性評価領域をどの程度改善できるのか。また、その効果が現れる条件は何か。**

この問いに対して以下の二段階で評価する。

1. Residual RLを固定してLyapunov関数を比較し、評価関数の選択による影響を把握する。
2. Lyapunov関数を固定して制御方策を比較し、Safety Filterの追加的な寄与と介入の必要性を分析する。

ここでのSafe RLは学習済み方策に対する事後的な安全フィルタリングを指し、学習過程の安全性を保証する強化学習アルゴリズムの提案ではない。

## 2. Problem Formulation

### 2.1 対象システムと制御方策

前回と同じ二次元非線形離散時間システムを対象とする。

```math
x_{k+1}=Ax_k+Bu_k+d(x_k),
```

```math
A=\begin{pmatrix}1&0.1\\0&1\end{pmatrix},\qquad
B=\begin{pmatrix}0\\0.1\end{pmatrix},\qquad
d(x)=\begin{pmatrix}0\\0.02x_1^3\end{pmatrix}.
```

線形部に対して $`Q=\mathrm{diag}(1,0.1)`$、$`R=0.01`$ のLQRを設計し、得られたゲイン $`K=(7.60447174,\ 4.97764814)`$ を全比較で固定する。このLQRは線形モデルに基づく設計であり、非線形項 $`d(x)`$ を直接補償するものではない。そこで、非線形系での制御性能の改善を目的として、学習済みSACによる残差入力を追加する。非線形項を厳密に打ち消すことは仮定しない。

$`\pi(x)`$ を学習済みSACの残差方策とし、原点補正と倍率 $`\lambda`$ によって次の制御入力を定義する。

```math
r(x)=\pi(x)-\pi(0),\qquad
u_\lambda(x)=-Kx+\lambda r(x),\qquad
\lambda\in[0,1].
```

| 制御方策 | 残差倍率 |
|:--|:--|
| LQR | $`\lambda=0`$ |
| Residual RL | $`\lambda=1`$ |
| Safety Filter付きResidual RL | $`\lambda=\lambda^{\ast}(x)`$ |

Residual SACは100,000ステップ学習済みの同一モデル（seed 0）を使用し、再学習は行わない。原点補正により原点が平衡点となる（Safety Filterの場合も原点で倍率が実行可能）。状態 $`x`$ を固定すると、次状態は倍率 $`\lambda`$ に関してアフィンとなる。

```math
f_\lambda(x)=a(x)+\lambda b(x),\qquad
a(x)=(A-BK)x+d(x),\quad b(x)=Br(x).
```

この表現は、第2.2節の減少条件における次状態の計算と、第4.2節で二次形式のマージンを $`\lambda`$ の凸二次式として導出する際に用いる。

モデルは既知とし、外乱、モデル誤差、合算入力に対する飽和や状態制約は今回の検討範囲に含めない。

### 2.2 Lyapunov減少条件と評価領域

正定値関数 $`V`$ の劣位集合と減少条件を次のように定義する。

```math
\Omega_c(V)=\{x:V(x)\le c\},\qquad
m_V(x,\lambda)=V(f_\lambda(x))-V(x)+\alpha\|x\|_2^2,
\qquad \alpha=0.05.
```

理論上、コンパクトな劣位集合の全点で $`m_V(x,\lambda(x))\le0`$ が成立し、閉ループが定義されていれば、集合の正不変性が従う。また、時刻方向に減少式を加算すれば $`\alpha\sum_{k=0}^{N-1}\|x_k\|_2^2\le V(x_0)`$ となり、原点への収束が従う。

一方、本検討は有限サンプルによる数値評価である。許容値 $`\varepsilon=10^{-8}`$ を用い、探索サンプル集合 $`\mathcal{S}`$ における最小検出違反レベルと評価レベルを

```math
\widehat c_{\mathrm{vio}}
=\min_{x\in\mathcal{S}:\,m_V(x,\lambda(x))>\varepsilon}V(x),
\qquad
c_{\mathrm{eval}}=0.99\widehat c_{\mathrm{vio}}
```

と定義する。違反が検出されない場合は、探索範囲で上限を特定できなかったものとする。Safety Filterの場合は、後述するすべての候補倍率が実行不可能な状態を違反点とする。

採用した劣位集合について、別の検証点で減少条件違反と集合逸脱の有無を確認する。ただし、有限サンプルの最小値と0.99倍の余裕によって連続領域全体での条件成立が保証されるわけではない。本稿ではこの集合を「安定性評価領域」と呼ぶ。

## 3. Lyapunov Function Design

Safety Filterの効果が候補関数の選択に左右されることを考慮し、DARE由来の二次形式をそのまま使用するのではなく、Residual RLを固定して評価関数を設計する。

### 3.1 二次形式とニューラル補正

DARE由来の二次形式を $`V_D(x)=x^\top P_Dx`$、形状を数値最適化した二次形式（Optimized Quadratic）を $`q(x)=x^\top P_Qx`$ とする。第2.1節のLQR設計に用いたDARE解は次のとおりである。

```math
P_D\simeq
\begin{pmatrix}
6.54568563 & 1.31501574\\
1.31501574 & 0.72926639
\end{pmatrix}.
```

固定した $`\alpha=0.05`$ に対し $`P`$ の全体スケールを大きくするだけでも、減少条件の実質的な厳しさが変化する。そのため、二次形式の全体スケールを揃え、形状による改善を評価できるように、

```math
P_Q\succ0,\qquad \det P_Q=\det P_D\simeq3.04428212
```

を課す。この条件の下で、Residual RLを固定し、評価面積 $`\pi c_{\mathrm{eval}}/\sqrt{\det P_Q}`$ を大きくするよう二次形式の形状パラメータを数値探索した。得られた行列は次のとおりである（表示は丸め値）。行列式の制約と減少率 $`\alpha`$ の関係、および形状パラメータの定義は付録A.1に示す。

```math
P_Q=
\begin{pmatrix}
11.07436487 & 1.67591225\\
1.67591225 & 0.52851464
\end{pmatrix}.
```

続いて、この二次形式の原点近傍の特性を保持しながら、ニューラル関数による補正を加える。

```math
h_\theta(x)=g_\theta(x)-g_\theta(0)-J_{g_\theta}(0)x,
\qquad
V_\theta(x)=q(x)+h_\theta(x)^2.
```

$`g_\theta:\mathbb{R}^2\to\mathbb{R}`$ は2–64–64–1の全結合Tanhネットワークであり、$`J_{g_\theta}(0)`$ は原点でのJacobian（状態に関する一次微分、$`1\times2`$ の行ベクトル）を表す。ネットワークの出力から原点での定数項と一次項を除くため、$`h_\theta(0)=0`$、$`\nabla h_\theta(0)=0`$ となる。Taylor展開より $`V_\theta(x)=q(x)+O(\|x\|^4)`$ が得られる（付録A.2）。これにより関数の正定値性と原点近傍の二次形式を構造的に保持できる。ただし、この構造自体が減少条件を保証するわけではない。

Residual RLを固定し、面積の滑らかな近似を拡大しつつ、集合内の正の減少条件マージンをペナルティとする損失でネットワークと学習用レベルを最適化する。学習後はネットワークを固定し、学習時とは別に最小違反レベルを探索する。得られた二次形式・ニューラル関数は、共通する手順で最終評価する。

### 3.2 探索領域の設定と面積評価

#### 探索境界を直接の上限としない評価レベルの決定

第2.2節で定義した評価レベルを決めるため、有限の探索領域にサンプル点を配置し、各状態 $`x`$ について対象方策の次状態と減少条件マージンを計算する。検出した違反点のうち $`V(x)`$ が最も小さい点を求め、その値の0.99倍を評価レベルとする。探索領域外の状態を初期状態とする数値評価は行わない。

前回は有界な探索領域を設け、採用する劣位集合がその内側に収まるようにしていた。その場合、領域内部で違反点が検出されなくても、探索境界に達すると評価レベルをそれ以上大きくできない。したがって、評価面積が制御方策やLyapunov関数の違いではなく、探索領域の選択に左右される場合がある。本検討ではこの影響を避けるため、**検出した違反点が評価レベルを制限し、探索境界はそれを制限しない**条件を確認する。

具体的には、両関数に共通する二次形式 $`q(x)=x^\top P_Qx`$ を用いて、以下の楕円状の探索領域を設定した。

```math
\mathcal{D}_C=\{x:q(x)\le C\},\qquad C=900.
```

$`C=900`$ はNeuralの学習・最終評価の実装で用いた有限探索の上限であり、理論的に導いた定数ではない。

Optimized QuadraticとNeuralについては、第3.1節の定義から

```math
V_Q(x)=q(x),\qquad
V_\theta(x)=q(x)+h_\theta(x)^2\ge q(x)
```

である。すなわち $`V(x)\ge q(x)`$ は両関数の構造から成立する不等式である。

ここで確認したいことは、探索領域外を数値的に調べなくても評価レベルを決定できるか、という点である。もし領域外に検出済みの違反点よりも小さな $`V`$ 値を持つ違反点が存在すれば、評価レベルをさらに下げる必要がある。

しかし、探索領域内で検出した最小違反レベルが $`\widehat c_{\mathrm{vio}}<C`$ を満たせば、領域外の任意の状態について

```math
x\notin\mathcal{D}_C
\ \Longrightarrow\
V(x)\ge q(x)>C>\widehat c_{\mathrm{vio}}>c_{\mathrm{eval}}.
```

が成立する（正の検出違反レベルを想定）。すなわち、領域外に違反点が存在しても、その $`V`$ 値は検出済みの最小違反レベルより必ず大きい。評価レベルには影響せず、採用する劣位集合 $`\Omega_{c_{\mathrm{eval}}}(V)`$ に含まれることもない。

以上により、探索境界は検出違反レベルから決めた評価レベルを制限せず、採用集合も境界で切り取られない。最終比較ではすべての検出違反レベルが900未満（最大755.5830）であり、この条件を満たした。違反点が検出されない場合やこの条件を満たさない場合には、探索上限の拡大等が必要となる。なお、これは探索境界の影響を排除する議論であり、領域内のサンプル点間に違反点が存在する可能性は残る。

#### 等面積の極座標サンプリング

次に、探索領域内で違反点の探索と評価面積の計算を行う。直交格子ではなく、探索領域を円に変換したうえで極座標方向に等面積に分割する。このとき、半径そのものではなく半径の二乗を一様に離散化することで、面積の重みを揃えることができる。

具体的には $`z=P_Q^{1/2}x`$ と変換すると、$`q(x)=\|z\|^2`$ となり、$`\mathcal{D}_C`$ は $`z`$ 空間上で半径 $`\sqrt C`$ の円になる。半径の二乗を表すスカラーを $`\eta=q(x)`$、角度を $`\varphi`$ とすると、

```math
x=P_Q^{-1/2}\sqrt{\eta}
\begin{pmatrix}\cos\varphi\\\sin\varphi\end{pmatrix},
\quad 0\le\eta\le C,\quad 0\le\varphi<2\pi.
```

$`\eta`$ と $`\varphi`$ をそれぞれ一様分割したとき、各格子セルは元の状態空間でも同じ面積を持つ（付録A.3）。よって全 $`N=N_\varphi N_\eta`$ 点のうち採用集合に含まれる点数を $`N_{\mathrm{in}}`$ と数えれば、数値評価面積は

```math
\widehat A_V=\frac{N_{\mathrm{in}}}{N}
\frac{C\pi}{\sqrt{\det P_Q}}
```

となる。

#### 探索・面積評価・検証の格子

低い $`V`$ 値にある違反点を見落とすと、最小検出違反レベル、ひいては評価面積を過大に見積もる可能性がある。そのため、探索格子を段階的に細分化し、さらに原点近傍と違反候補点の周辺を重点的に探索する。一方、探索に用いた点だけで条件を確認すると見落としを検出しにくいため、最終の面積評価と集合内検証には、探索格子からサンプル位置を規則的にずらした共通の格子を用いる。

| 用途 | 分割数（角度 × $`\eta`$） | サンプル数 |
|:--|--:|--:|
| 探索1 | 720 × 1000 | 720,000 |
| 探索2 | 1440 × 2000 | 2,880,000 |
| 探索3 | 2880 × 4000 | 11,520,000 |
| 最終の面積評価・集合内検証 | 2880 × 4000 | 11,520,000 |

探索1〜3に加え、原点近傍の対数間隔サンプル（2880角度 × 200レベル、$`\eta=10^{-16}`$～1）と、違反候補点を中心に各座標の幅を $`\pm0.2`$、$`\pm0.02`$、$`\pm0.002`$ と順に狭める局所探索（各候補・各段階で201 × 201点）を用いた。

具体的な評価手順は以下のとおりである。

1. 探索1〜3と原点近傍・局所探索で検出した違反点のうち最小の $`V`$ 値を採用し、その0.99倍を評価レベルとする。
2. 探索に用いた格子とはサンプル位置をずらした最終の等面積格子11,520,000点（角度間隔0.125度、$`\eta`$ の間隔0.225）で、$`V(x)\le c_{\mathrm{eval}}`$ を満たす点を数えて面積 $`\widehat A_V`$ を算出する。
3. 同じ最終格子のうち採用集合に含まれる点について、減少条件と集合逸脱を検証する。原点近傍の追加格子および原点でも検証するが、これらの補助点は面積計算に含めない。

最終格子は面積評価と集合内検証に共用しており、ランダムに分割したものではない。探索格子と最終格子のサンプル位置の定義は付録A.3に示す。

## 4. Lyapunov-Based Safety Filter

### 4.1 最大許容残差倍率

状態 $`x`$ において、数値許容値を含めた減少条件を満たす倍率の集合を

```math
\Lambda_V(x)=\{\lambda\in[0,1]:m_V(x,\lambda)\le\varepsilon\}
```

とする。Safety Filterはこの集合が空でないとき、学習済み方策の残差入力をできるだけ維持するため、最大許容倍率を採用する。

```math
\lambda^{\ast}(x)=\max\Lambda_V(x),\qquad
u_{\mathrm{SF}}(x)=-Kx+\lambda^{\ast}(x)r(x).
```

このとき重要なのは、状態を以下の三つに分類できることである。

| 状態の分類 | 条件 | フィルタの意味 |
|:--|:--|:--|
| 残差入力をそのまま許容 | $`1\in\Lambda_V(x)`$ | $`\lambda^{\ast}(x)=1`$、調整不要 |
| 調整によって回復可能 | $`1\notin\Lambda_V(x)`$、$`\Lambda_V(x)\ne\varnothing`$ | 残差を調整して減少条件を満たす |
| 実行不可能 | $`\Lambda_V(x)=\varnothing`$ | この補間範囲内では減少条件を満たせない |

$`\lambda=0`$ のLQRが常に条件を満たすとは限らない。実行不可能時には、LQRへの切り替えを自動的に安全なフォールバックとみなすことはできない。

Fig. 1に制御構成を示す。Safety Filterは既知のモデルから候補倍率における次状態を予測し、減少条件の確認結果をもとに残差倍率を決定する。この図は実行可能な場合の入力生成を示しており、実行不可能時に保証された代替入力の存在を仮定しない。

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

この分類により、Safety Filterは常に制御入力を改善する装置ではなく、元の方策が条件を満たさない状態に対して、回復可能な入力が存在する場合に作用する仕組みであることが分かる。

### 4.2 許容倍率の計算

二次形式では、次状態のアフィン構造からマージンが凸二次式となる。

```math
m_q(x,\lambda)
=(b^\top P_Qb)\lambda^2+2a^\top P_Qb\,\lambda
+a^\top P_Qa-x^\top P_Qx+\alpha\|x\|^2.
```

したがって、許容倍率集合は空集合または閉区間となり、連続倍率に対する最大値を解析的に求めることができる。

一方、ニューラル関数に対してはマージンの凸性や単調性を一般には仮定できない。本検討では倍率を離散化し、$`\lambda=1`$ から降順に探索して最初に条件を満たす候補を採用する。最終結果は候補集合 $`\mathcal{L}_\delta=\{0,0.001,\ldots,1\}`$（1001点）に基づく。すなわち数値実装で用いる許容集合は $`\Lambda_V(x)\cap\mathcal{L}_\delta`$ であり、その最大値を探索する。離散候補間にある狭い許容区間は見落とし得るため、以下の結果は連続倍率での最適解を保証しない。

## 5. Numerical Results

### 5.1 評価関数の寄与（Residual RLを固定）

同一のResidual RL方策のもと、Optimized QuadraticとNeuralに共通の最終評価手順を適用した結果を示す。

| 評価指標 | Optimized Quadratic | Neural |
|:--|--:|--:|
| 評価レベル $`c_{\mathrm{eval}}`$ | 399.2634 | 746.6740 |
| 数値評価面積 $`\widehat A_V`$ | 719.0984 | 1018.9251 |

両者とも、採用集合内の独立検証点では数値許容値を超えるマージンおよび集合逸脱は検出されなかった。原点近傍の補助検証格子を含めた厳密な正のマージンの件数は両者とも6,218点であったが、最大マージンは約 $`2.26\times10^{-14}`$ であり、数値許容値 $`10^{-8}`$ を十分に下回った。

![Fixed residual RL: optimized quadratic and neural sublevel comparison](figures/lyapunov_comparison.png)

*Fig. 2. Sampled stability-assessment regions for the optimized quadratic and neural Lyapunov functions under the same fixed residual RL policy. Contours correspond to their respective evaluation levels; crosses denote the detected minimum-violation states.*

ニューラル補正によって評価面積は**41.69%**拡大した。ここでは方策が固定されているため、閉ループダイナミクスは変化していない。この拡大は評価関数の変更によるものであり、真の吸引領域の拡大を意味しない。

ここで、第3.1節にて定義した $`q(x)=x^\top P_Qx`$ は、Optimized Quadraticそのものを表す。Neuralはこれに非負のニューラル補正項を加えた $`V_\theta(x)=q(x)+h_\theta(x)^2`$ である。

したがって、同一のレベル $`c`$ に対しては

```math
\Omega_c(V_\theta)\subseteq\Omega_c(q)
```

が成立する。一方、実際の評価レベルは関数ごとに異なり、Optimized Quadraticでは399.2634、Neuralでは746.6740となった。今回の面積拡大は、同じレベルでNeuralの劣位集合が大きくなったためではなく、より高い評価レベルを採用でき、その結果として劣位集合の面積が増加したものである。

### 5.2 制御方策の寄与（Neuralを固定）

上記のニューラル関数を固定し、LQR、Residual RL、Safety Filterを同一の評価手順で比較した。

| 評価指標 | LQR ($`\lambda=0`$) | Residual RL ($`\lambda=1`$) | Safety Filter ($`\lambda=\lambda^{\ast}(x)`$) |
|:--|--:|--:|--:|
| 最小検出違反レベル $`\widehat c_{\mathrm{vio}}`$ | 747.3023 | 754.2161 | 755.5830 |
| 評価レベル $`c_{\mathrm{eval}}`$ | 739.8293 | 746.6740 | 748.0271 |
| 数値評価面積 $`\widehat A_V`$ | 1009.6981 | 1018.9251 | 1020.7437 |
| 面積差（直前の方策に対して） | — | +0.914% | +0.178% |
| 集合内の許容値超過点 | 0 | 0 | 0 |
| 集合逸脱点 | 0 | 0 | 0 |
| 採用集合内でのSF介入点（検証点） | — | — | 0 |

![Comparison of LQR, Residual RL, and safety-filtered Residual RL](figures/policy_comparison.png)

*Fig. 3. Stability-assessment regions under LQR, residual RL, and residual RL with safety filtering using the same frozen neural Lyapunov function. The local detail is drawn by evaluating the function on a fine plotting grid; reported areas are obtained from the original validation CSV. The different contours reflect the selected evaluation levels, not a demonstrated enlargement of the actual region of attraction.*

最小違反レベルの探索では、Residual RLが違反した状態の一部でSafety Filterによる条件の回復を確認した。例えば、RLの最小検出違反点 $`x^{\ast}=(-6.090609,\,-0.057156)^\top`$ において、残差倍率を1から0.999に変更すると数値減少条件を満たす（詳細は第6.2節）。Safety Filterの最小検出違反レベルはResidual RLより高くなり、その0.99倍で定める評価レベルも上昇した。このとき数値評価面積は **0.178%** 増加した。

一方、採用したSafety Filter集合内の独立検証点では残差倍率はすべて1であり、入力調整の必要性は観測されなかった。探索中の違反点における回復と、採用集合内における介入の有無を区別して考察する（第6.3節）。

## 6. Discussion

### 6.1 Safety Filterによる改善の条件

同一のLyapunov関数に対し、元のResidual RLが数値減少条件を満たす状態集合を

```math
\mathcal{F}_{\mathrm{RL}}=\{x:m_V(x,1)\le\varepsilon\}
```

とし、Safety Filterが実行可能な状態集合を

```math
\mathcal{F}_{\mathrm{SF}}=\{x:\Lambda_V(x)\ne\varnothing\}
```

とすると、倍率1が選択肢に含まれることから $`\mathcal{F}_{\mathrm{RL}}\subseteq\mathcal{F}_{\mathrm{SF}}`$ が成立する。実際の数値探索では $`\Lambda_V(x)`$ を $`\Lambda_V(x)\cap\mathcal{L}_\delta`$ に置き換えるが、倍率1を含むためこの包含関係は同様に成立する。

フィルタによって条件を回復できる状態は差集合

```math
\mathcal{C}=\mathcal{F}_{\mathrm{SF}}\setminus\mathcal{F}_{\mathrm{RL}}
```

で表される。共通の探索サンプルを用いる場合、Safety Filterの違反集合はResidual RLの違反集合に含まれる。このため、両者で違反が検出されれば、最小検出違反レベルについて $`\widehat c_{\mathrm{SF,vio}}\ge\widehat c_{\mathrm{RL,vio}}`$ が成立する。

しかし、$`\mathcal{C}`$ が存在することと、劣位集合の評価面積が大きく増えることは同じではない。最小違反レベルで劣位集合の上限を決める本評価では、元の方策の上限を決める低い $`V`$ 値の違反が補正可能か、またそれより少し高いレベルに補正不可能な状態が残っていないかが重要である。

したがってSafety Filterの効果を評価する際には、

- 元の方策がどの程度の範囲で減少条件を満たしているか
- 違反のうち、残差倍率の変更によって回復可能なものはどれか
- フィルタでも回復できない状態が、どのLyapunovレベルに存在するか

を区別する必要がある。元の方策がすでに条件を広い範囲で満たす場合や、評価領域を制限する違反が倍率調整では回復できない場合には、Safety Filterの追加効果は小さくなり得る。

### 6.2 最小検出違反点における回復可能性

この違いを具体的に確認するため、各方策で検出した最小違反点を $`x_j^{\ast}`$（$`j`$ はLQR、RL、SF）とし、その近傍で次のマージンを比較した。

```math
m_{V_\theta}(s x_j^{\ast},\lambda),\qquad
s\in\{0.99,1,1.01\},\quad \lambda\in\mathcal{L}_\delta.
```

ここで $`s`$ は検出点の状態座標の倍率であり、残差倍率 $`\lambda`$ や評価レベル $`c`$ の倍率ではない。各パネルは異なる検出点の近傍を示している。

![Lyapunov margin versus residual multiplier at detected limiting points](figures/lambda_margin.png)

*Fig. 4. Lyapunov decrease margins over the sampled residual multipliers in the vicinity of each detected limiting point. The bottom panels detail the residual RL and safety-filter limiting points at $`s=1`$ near $`\lambda=1`$. The horizontal threshold is the numerical tolerance $`10^{-8}`$ (visually near zero).*

理論上は $`m_V>0`$ が減少条件違反であるが、数値評価では $`m_V>\varepsilon=10^{-8}`$ を違反と判定する。したがって $`0<m_V\le\varepsilon`$ は数値的には許容する。

特に $`s=1`$、すなわち検出した違反点そのものにおける結果を示す。

| 評価指標 | RLの最小検出違反点 | SFの最小検出違反点 |
|:--|--:|--:|
| $`x_1^{\ast}`$ | −6.090609 | 6.141530 |
| $`x_2^{\ast}`$ | −0.057156 | 0.149557 |
| $`V_\theta(x^{\ast})`$ | 754.2161 | 755.5830 |
| $`m_{V_\theta}(x^{\ast},0.999)`$ | $`-1.759\times10^{-3}`$ | $`+1.734\times10^{-3}`$ |
| $`m_{V_\theta}(x^{\ast},1)`$ | $`+2.438\times10^{-5}`$ | $`+1.624\times10^{-5}`$ |
| 最大の許容候補倍率 | 0.999 | なし |

RLの違反点では $`\lambda=1`$ で数値許容値を超える一方、$`\lambda=0.999`$（残差倍率を0.1%低下）で減少条件を回復できる。これは探索範囲内でSafety Filterの入力調整が有効に作用する具体例である。SFの違反点では、1001個の候補倍率すべてを探索しても許容値以下のマージンは得られず、最小のマージンは $`\lambda=1`$ の約 $`1.624\times10^{-5}`$ であった。したがって、後者はこの離散探索における実行不可能状態である。

この結果は、Residual RLの検出違反点は回復できるものの、わずかに高いLyapunovレベルで回復不可能な点が残ることを示している。したがって、検出違反レベルの上昇は小さかった。

### 6.3 探索時の回復と採用集合内の介入

Residual RLとSafety Filterは同じニューラルLyapunov関数を用いているため、同じ評価レベルであれば劣位集合の形状と面積は一致する。今回の面積差は、Safety Filterでより高い最小違反レベルが検出され、それに基づく評価レベルが高くなったことによる。

最小検出違反レベルと、その0.99倍で決めた評価レベルの関係を以下に示す。

```math
\underbrace{746.6740}_{c_{\mathrm{RL,eval}}}
<
\underbrace{748.0271}_{c_{\mathrm{SF,eval}}}
<
\underbrace{754.2161}_{\widehat c_{\mathrm{RL,vio}}}
<
\underbrace{755.5830}_{\widehat c_{\mathrm{SF,vio}}}.
```

探索段階では、Residual RLの最小検出違反点に対して倍率0.999による回復が確認された。しかし、0.99倍の余裕を設けたSFの採用レベル748.0271はRLの最小検出違反レベル754.2161よりも低いため、この回復可能な違反点自体はSFの採用集合に含まれない。

また、SFの採用集合内の独立検証点ではすべて $`\lambda^{\ast}(x)=1`$ であり、RLとSFの制御入力および次状態は一致した。この検証点に限れば、SFの評価レベル748.0271をRLに用いても、同じ数値減少条件と集合逸脱の検証結果が得られる。これは別のRL再評価を実施した結果ではなく、入力の一致から従う。

以上の結果から、Safety Filterは残差入力の調整によって減少条件の違反を回復し、数値評価面積を0.178%拡大した。採用集合内の検証点では残差倍率がすべて1であり、学習済み方策の出力が維持された。これらは、元の方策を可能な限り維持しつつ、必要な状態において減少条件を回復するというSafety Filterの役割を示す一つの結果である。

工学的には、Safety Filterの効果を高めるためには、Lyapunov関数の設計、入力調整なしで元の方策が減少条件を満たす範囲、および入力調整によって違反を回復できる範囲を併せて考えることが重要である。

## 7. Conclusion and Future Work

本検討では、Residual RLに対するLyapunovベースのSafety Filterの寄与を、評価関数の変更による領域拡大と区別して数値評価した。固定方策に対してニューラル補正により評価面積は41.69%拡大した。一方、ニューラル関数を固定した場合、Safety FilterはResidual RLの最小検出違反点における減少条件を回復したものの、評価面積の追加的な増加は0.178%にとどまった。最小検出違反レベルの0.99倍で採用した集合内の独立検証点では、元のResidual RLの入力のままで条件を満たした。

本検討から得られた知見は、Safety Filterの有効性を面積の変化だけでなく、**元の方策が入力調整なしで減少条件を満たす範囲、違反を回復できるかどうか、回復不能な状態の位置、採用集合内での介入の必要性**から評価することの重要性である。

今後の課題は以下のとおりである。

- 有限サンプルによる評価から、連続状態空間の減少性、正不変性、安定性および再帰的実行可能性の保証へ発展させる。今回の検証では許容値 $`10^{-8}`$ を使用しており、NeuralのRL・SFについて最大マージン約 $`2.26\times10^{-14}`$ が記録されているため、厳密な減少条件の確認とは区別する必要がある。
- 他の非線形システム、学習seedおよび候補関数に対する評価を行い、知見の一般性とロバスト性を検証する。
- 倍率の離散化に対する感度、実入力の制約、モデル誤差、過渡応答、制御コスト、実機上の計算時間を評価する。
- 評価レベルに設ける余裕に対する感度、実軌道での介入頻度、および全探索域の回復可能状態の面積を評価する。

## 再現方法

本リポジトリには、評価コード（[src/](src/)）、学習済みモデル（[models/](models/)）、参照CSV（[results/reference/](results/reference/)）および掲載図（[figures/](figures/)）を収録している。

依存ライブラリは [requirements.txt](requirements.txt) を参照する。リポジトリのルートディレクトリから、以下のコマンドで固定モデルを用いた最終比較を再計算し、参照データに基づく掲載図を再生成できる。

```bash
python src/validate_neural_lyapunov.py
python src/evaluate_safety_filter.py
python src/plot_figures.py
```

通常の最終比較には再学習は不要である。再計算の結果は `results/recomputed/` に保存され、参照CSVとは分離される。軽量動作確認、再学習、再計算結果からの描画、および再現性確認の詳細は [REPRODUCE.md](REPRODUCE.md) に示す。

## Appendix A. 数理的な補足

### A.1 二次形式のスケール、行列式と減少率

二次形式 $`V_P(x)=x^\top Px`$ と次状態 $`f_\lambda(x)`$ に対し、定数 $`\alpha>0`$ を用いた厳密な減少条件は

```math
\Delta V_P(x,\lambda)+\alpha\|x\|^2\le0,\qquad
\Delta V_P=V_P(f_\lambda(x))-V_P(x)
```

である。ここで $`s>0`$ として $`P`$ を一律に $`sP`$ に変更すれば、関数値と差分はともに $`s`$ 倍される。

```math
\Delta V_{sP}+\alpha\|x\|^2\le0
\quad\Longleftrightarrow\quad
\Delta V_P+\frac{\alpha}{s}\|x\|^2\le0.
```

したがって $`\alpha`$ を固定したまま $`s`$ を大きくすることは、もとの関数に対して要求する減少率を $`\alpha/s`$ に緩和することと等価である。数値許容値を含む条件も同様に、

```math
m_{sP}(x,\lambda)\le\varepsilon
\quad\Longleftrightarrow\quad
\Delta V_P+\frac{\alpha}{s}\|x\|^2\le\frac{\varepsilon}{s}
```

となる。二次形式の劣位集合については、レベルも同時に $`sc`$ に変えれば $`\Omega_{sc}(sV_P)=\Omega_c(V_P)`$ が成立するため、この一律のスケール変更だけで幾何学的形状が改善するわけではない。しかし、固定の減少率に基づく評価では、採用可能なレベルが変化し得る。

二次元では $`\det(sP)=s^2\det P`$ なので、$`\det P=\det P_D`$ を課すことで一律の拡大・縮小を排除し、固有値の幾何平均を一致させられる。これは全方向の固有値を同一にする条件ではなく、楕円の形状と向きは変更できる。

実際の形状探索では、回転行列

```math
R_\phi=
\begin{pmatrix}
\cos\phi&-\sin\phi\\
\sin\phi&\cos\phi
\end{pmatrix}
```

を用いて

```math
P(\rho,\phi)=\sqrt{\det P_D}\,
R_\phi
\begin{pmatrix}e^\rho&0\\0&e^{-\rho}\end{pmatrix}
R_\phi^\top
```

とパラメータ化した。この構造は $`P\succ0`$ と $`\det P=\det P_D`$ を満たす。今回の数値探索で選択された値は $`\rho=1.8712`$、$`\phi=8.816^\circ`$ である。設計したLQRゲインは変更せず、二次形式の評価関数のみ変更している。

### A.2 原点でのJacobianとニューラル補正

ネットワーク $`g_\theta:\mathbb{R}^2\to\mathbb{R}`$ のJacobianを

```math
J_{g_\theta}(0)=
\begin{pmatrix}
\left.\dfrac{\partial g_\theta}{\partial x_1}\right|_{x=0} &
\left.\dfrac{\partial g_\theta}{\partial x_2}\right|_{x=0}
\end{pmatrix}
```

と定義する。Tanhを用いた滑らかなネットワークの原点近傍におけるTaylor展開は

```math
g_\theta(x)=g_\theta(0)+J_{g_\theta}(0)x+O(\|x\|^2)
```

である。ここで $`g_\theta(0)`$ は定数項、$`J_{g_\theta}(0)x`$ は一次項である。これらを除いた $`h_\theta(x)`$ は $`O(\|x\|^2)`$ となり、その二乗は $`O(\|x\|^4)`$ となる。

したがって、

```math
V_\theta(x)=x^\top P_Qx+O(\|x\|^4),\qquad
\nabla^2 V_\theta(0)=2P_Q
```

が成立し、原点近傍の二次特性を変えずに非線形補正を付加できる。また $`V_\theta(x)\ge q(x)>0`$（$`x\ne0`$）であるため正定値性も構造的に確保される。これは候補関数の性質であり、閉ループの減少条件が自動的に成立するという意味ではない。

### A.3 等面積格子の原理

$`z=P_Q^{1/2}x`$ における極座標を $`(r,\varphi)`$ とすると、二次元の面積要素は $`dA_z=r\,dr\,d\varphi`$ である。$`\eta=r^2`$ と置けば $`r\,dr=d\eta/2`$ となる。さらに線形変換 $`x=P_Q^{-1/2}z`$ の面積倍率を考慮すると、

```math
dA_x=\frac{1}{2\sqrt{\det P_Q}}\,d\eta\,d\varphi.
```

したがって $`\eta`$ と $`\varphi`$ を一様に離散化すれば、各格子セルの面積が一定となる。$`0\le\eta\le C`$、$`0\le\varphi<2\pi`$ を積分すると、探索領域の面積は $`C\pi/\sqrt{\det P_Q}`$ となる。

数値実装の等面積格子では、整数 $`i=0,\ldots,N_\eta-1`$、$`j=0,\ldots,N_\varphi-1`$ に対し

```math
\eta_i=(i+p)\frac{C}{N_\eta},\qquad
\varphi_j=(j+p)\frac{2\pi}{N_\varphi}
```

を用いた。探索格子ではセル中心に対応する $`p=0.5`$、最終の独立した検証格子では $`p=0.23`$ とし、同一の点を再利用しない。補助的な原点近傍の対数間隔サンプルや局所探索はこの等面積算出には含めない。
