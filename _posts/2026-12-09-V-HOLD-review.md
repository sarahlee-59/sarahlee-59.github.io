---
title: "[Paper Review] V-HOLD: Stabilizing Flow Trajectories to Rethink the Edit–Preservation Trade-off (ECCV 2026)"
date: 2026-12-09 13:37:00 _0900
categories: [Diffusion, Image Editing]
tags: [flow-matching, flowedit, trajectory-stability, identity-preservation, training-free, eccv2026]
math: true
media_subpath: /assets/img/posts/v-hold/
---

[Paper (ECCV)](https://eccv.ecva.net/virtual/2026/poster/5540)

> V-HOLD는 FlowEdit에서 매 step마다 편집 방향을 새롭게 추정하던 방식을, 여러 후보 중 이전 방향과 가장 일관된 후보를 선택하고 일정 step 동안 유지하는 방식으로 바꾼다. 이를 통해 편집 과정의 불안정성을 줄이고 원본 정보를 보존한다.

## 1. Overview

### Problem
이 논문은 이미지 편집 과정에서 최종 편집 결과뿐 아니라 **편집 과정에서 latent가 어떤 trajectory를 따라 이동하는지**에 주목하여 원본의 구조나 배경이 달라지는 문제를 해결하고자 한다.

### Limitation
기존 inversion-free flow editing 방법인 **FlowEdit**(ICCV 2025)은 원본 이미지를 노이즈 상태로 되돌리는 준비 과정 없이 바로 편집을 시작한다. 편집할 때는 latent를 조금씩 움직일 때마다 새 노이즈를 뽑아서 어느 방향으로 얼마나 움직일지 다시 계산하기 때문에, 매번 움직임이 들쭉날쭉해질 수 있다.

![Figure 4](fig4.png)
하지만 논문의 trajectory 분석에서는 편집 과정에서 latent가 크게 또는 불규칙하게 움직인다고 해서 반드시 더 좋은 편집 결과가 나오는 것은 아니다.

### Cause
FlowEdit은 각 timestep에서 Gaussian noise를 샘플링하여 source와 target의 noisy latent를 만들고, 두 latent의 velocity 차이로 편집 방향을 추정한다. 매 step마다 noise를 새로 샘플링하기 때문에 추정된 편집 방향에는 stochastic estimation noise가 포함될 수 있다.

저자는 편집 과정에서 이런 추정 오차가 반복적으로 발생하면 latent 업데이트가 불안정해지고, 편집 대상이 아닌 구조나 배경에도 변화가 생길 수 있다고 설명한다.

그렇다면 매 step마다 편집 방향을 다시 계산하는 대신, 한 번 계산한 방향을 여러 step 동안 유지하면 어떨까?

### Idea
그래서 저자는 Candidate selection과 Directional holding을 제안한다.
- **Candidate selection:** 여러 편집 방향 후보 중 reference direction과 cosine similarity가 가장 높은 후보를 선택한다.
- **Directional holding:** 선택한 velocity 벡터를 여러 integration step 동안 그대로 사용한다.

이를 통해 원본 정보의 손실을 줄이는 동시에 velocity를 계산하는 횟수도 줄일 수 있다. 기존 flow model의 파라미터나 velocity field 자체를 수정하지 않는 training-free 방식이다.

## 2. Method

### Overall Structure
![Figure 2](fig2.png)
_(A)는 FlowEdit, (B)는 V-HOLD의 편집 과정을 보여준다._

FlowEdit은 매 step마다 새로운 편집 방향을 계산한다. 반면 V-HOLD는 anchor step에서만 편집 방향을 계산하고, 선택한 방향을 다음 anchor step까지 사용한다.

여기서 동일한 방향을 사용한다는 것은 latent를 고정한다는 뜻이 아니다. latent는 매 step마다 업데이트되지만, 업데이트에 사용하는 velocity 벡터가 동일하다.

> **anchor step이란?**
> 편집 벡터를 새로 고르는 스텝이다. 논문에서는 스텝 수를 4, 각 anchor step에서 계산하는 후보 수는 3이라고 지정했다.
{: .prompt-tip }

### FlowEdit (Baseline)

먼저 flow-based model이 이미지를 생성하는 과정을 이해할 필요가 있다. Flow model은 현재 latent와 timestep, prompt를 입력받아 latent가 이동할 velocity를 예측하는 ODE(ordinary differential equation)을 사용한다.

$$
\frac{dz_t}{dt}=v_\theta(z_t,t;c)
$$

- $z_t$: timestep $t$에서의 latent
- $v_\theta$: 학습된 velocity field
- $c$: text condition

![Equation 2](eq2.png)
_FlowEdit에서는 source prompt와 target prompt에 각각 대응하는 velocity의 차이로 편집 방향을 계산한다._

![Equation 3](eq3.png)
_source와 target의 noisy latent는 동일한 Gaussian perturbation $\epsilon\sim\mathcal N(0,I)$를 이용하여 구성한다._

여기서 $x^{\mathrm{src}}$는 원본 이미지의 latent 표현, $z_t$는 현재 편집 경로의 latent, $\sigma_t$는 noise level이다. 
$z_t^{\mathrm{tgt}}$는 최종 편집 이미지가 아니라 현재 편집 latent에 source와 같은 perturbation을 반영한 상태다.

![Equation 4](eq4.png)
_하나의 noise sample만 사용하면 편집 방향이 우연히 샘플링된 noise에 영향을 받을 수 있으므로, FlowEdit은 여러 번 추정한 velocity 차이의 평균을 사용한다._

![Equation 5](eq5.png)
_이렇게 얻은 편집 방향으로 latent를 업데이트한다._

> 기준 스텝에서 고른 편집 벡터는 몇 스텝 동안 그대로 쓰고, latent는 그 벡터를 따라서 매 스텝 조금씩 움직인다.

### Measuring Trajectory Instability

저자는 편집 방향의 불안정성을 방향과 크기로 나누어 측정한다.

**1. Directional instability (Eq. 6–7)**
![Equation 6](eq6.png)
![Equation 7](eq7.png)

연속된 두 step의 편집 방향이 얼마나 유사한지 cosine similarity로 측정한다. 
같은 방향이면 instability는 0이고, 방향이 크게 달라질수록 값이 커진다.

**2. Magnitude volatility (Eq. 8–9)**
![Equation 8](eq8.png)
![Equation 9](eq9.png)
$\delta=10^{-8}$은 분모가 0에 가까워지는 것을 방지하기 위한 상수다. 
직전 step에 비해 velocity의 크기가 얼마나 달라졌는지를 계산하고 전체 step에 대해 평균을 낸다.

방향이 일정하더라도 크기는 크게 달라질 수 있고, 크기가 같더라도 방향은 달라질 수 있다. 그래서 두 특성을 별도로 측정한다.

### Candidate Selection
![Equation 10](eq10.png)
_V-HOLD는 $H$ step마다 anchor를 설정한다. 
각 anchor $a\in\{0,H,2H,\ldots\}$에서 $K$개의 Gaussian noise를 샘플링하고 편집 방향 후보를 계산한다._

![Equation 11](eq11.png)
![Equation 12](eq12.png)
_FlowEdit이 여러 후보의 평균을 사용했다면, V-HOLD는 reference direction $r$과 가장 유사한 후보 하나를 선택한다._

![Equation 13](eq13.png)
_첫 anchor에서는 첫 번째 후보를 reference direction으로 초기화한다. 이후 선택된 방향으로 reference를 갱신한다._

> 여기서 cosine similarity는 연속된 step의 trajectory 안정성을 측정하는 Eq. 6과 다르다. Eq. 11은 현재 anchor에서 여러 후보 중 하나를 선택하기 위한 기준이다.

### Directional Holding
![Equation 14, 15](eq14,15.png)
선택한 벡터 $d_a$를 이후 $H$개의 integration step에서 그대로 사용한다.

다음 anchor인 $a+H$에서 현재 latent와 timestep을 이용해 새로운 후보들을 계산한다.

논문에서는 기본값으로 $K=3$, $H=4$를 사용한다. 
즉, 네 step마다 세 개의 후보를 계산하고 그중 하나를 선택하여 네 step에 걸쳐 사용한다. 
선택한 벡터의 방향뿐 아니라 크기도 유지되지만 실제 latent 변화량은 각 step의 noise level 차이에 따라 달라질 수 있다.

### Why Direction Holding Works
![Equation 16](eq16.png)
_논문에서는 추정된 편집 방향을 다음과 같이 표현한다._

- $d_k^*$: underlying editing direction
- $\xi_k$: stochastic perturbation으로 인해 발생하는 편집 방향의 추정 오차

매 step마다 noise를 다시 샘플링하면 추정 오차도 새롭게 발생한다. V-HOLD는 편집 방향을 재추정하는 빈도를 낮춰 이러한 변동을 줄인다.

**Gaussian noise $\epsilon$과 estimation noise $\xi_k$는 같은 것일까?**

Gaussian noise는 noisy latent를 구성하기 위해 직접 샘플링한 입력 noise이고, estimation noise는 이 noise에 따라 달라진 velocity 추정값에서 발생하는 오차다. 따라서 둘은 서로 다른 공간에서 정의되며, 일반적으로 같은 값이 아니다.

또한 실제 $d_k^*$를 알고 있어야 V-HOLD를 적용할 수 있는 것은 아니다. Reference direction은 이전에 선택한 벡터일 뿐, 정답 방향을 의미하지 않는다. V-HOLD는 추정 오차를 직접 제거하기보다 재추정에 따른 변동을 억제하는 방법이다.

## 3. Experiments

### Setup

- Datasets: PIE-Bench (700 editing pairs), FlowEdit-Data (300 editing pairs)
- Backbones: SD3-medium, FLUX.1-dev
- Baselines: DDIB, SDEdit, RFEdit, FireFlow, iRFDS, RF-Inversion, FlowAlign, FlowEdit
- Metrics: LPIPS, DINO Dist, CLIP
- Random seeds: 0, 10, 42
- Default: $K=3$, $H=4$

LPIPS는 원본과의 지각적 차이, DINO Dist는 원본과의 semantic 차이, CLIP은 target prompt와 편집 이미지의 일치도를 평가한다. PIE-Bench에서는 mask가 있는 경우 공식 masked evaluation protocol을 사용한다.

### Results

#### 원본을 얼마나 잘 보존했을까?
두 백본과 두 데이터셋의 네 가지 조합 모두에서 V-HOLD의 DINO Dist가 비교 방법 중 가장 낮았다. 원본의 의미 정보를 더 잘 보존했다는 뜻이다. Target prompt와의 일치도(CLIP)는 FlowEdit과 비슷했고, LPIPS의 개선 여부는 조건에 따라 달랐다.

![Table 1](table1.png)
_Table 1. Quantitative Comparison(데이터셋과 백본별 편집 성능)_

![Figure 6](fig6.png)
_Figure 6. Qualitative Comparison(FlowEdit과 V-HOLD의 최종 편집 결과)_

![Figure 3](fig3.png)
_Figure 3. Trajectory Stabilization Analysis(Latent 업데이트 히트맵과 중간 편집 결과)_
Figure. 3에서 배경 쪽까지 보면 차이가 잘 드러난다. FlowEdit은 업데이트가 배경까지 넓게 퍼지고, V-HOLD는 편집 대상 쪽에 더 모여 있다. 중간 편집 이미지에서도 V-HOLD 쪽에 원본 구조가 더 잘 남아 있다.

#### 편집 경로는 얼마나 안정됐을까?
1000개 샘플의 중앙값을 비교하면, FlowEdit 대비 방향 **Instability**은 SD3에서 **85.8%**, FLUX에서 **74.3%** 줄었다. **Update Volatility**은 각각 **58.0%**, **29.3%** 줄었다.

![Table 2](table2.png)
_Table 2. 방법별 Instability와 Update Volatility_
Directional holding 구간에서는 같은 velocity를 쓰므로 벡터의 방향과 크기가 그대로다. 이 방식 자체가 두 지표를 낮추는 데 영향을 준다. 일부 inversion 기반 방법도 V-HOLD보다 Instability가 낮았으므로, 실제 편집 결과는 Table 1의 source preservation과 target alignment 지표까지 함께 봐야 한다.

![Figure 4](fig4.png)
_Figure 4. Editing trajectory stability vs. editing quality_
궤적이 불안정할수록 원본의 의미 정보가 더 많이 달라지는 경향이 보인다. Target prompt와의 일치도와는 관련성이 약했다. 이 그림은 실험에서 관찰한 상관관계를 보여준다.

#### Computational efficiency

V-HOLD는 한번 고른 velocity를 여러 스텝 동안 재사용해서 **velocity-field evaluations (NFE)** 횟수가 줄었다. Table 3에서 FLOPs와 **wall-clock editing time**도 줄었다. 이미지 한 장을 편집하는 데 FLUX.1-dev는 **6.94초**, SD3-medium은 **2.18초**가 걸렸다.

![Table 3](table3.png)
_Table 3. NFE, FLOPs, wall-clock editing time 비교_

### Ablation

**Candidate selection이나 directional holding을 빼면 어떻게 될까?** 둘 중 어느 쪽을 빼도 백본과 데이터셋의 네 가지 조합에서 모두 DINO Dist가 높아졌다. LPIPS와 CLIP의 변화는 조건에 따라 달랐다.

![Table 4](table4.png)
_Table 4. Candidate Selection과 Directional Holding을 하나씩 뺀 결과._

**후보는 몇 개를 만들고, 벡터는 얼마나 오래 쓸까?** $K$는 한 번에 만드는 후보 수이고, $H$는 고른 벡터를 사용하는 스텝 수다. $H$가 짧으면 벡터를 자주 다시 계산해서 스텝 사이의 변동을 줄이기 어렵다. 너무 길면 편집 도중에 방향을 바꿔야 할 때 대응하기 어렵다.

![Figure 5](fig5.png)
_Fig. 5. 후보 수 $K$와 유지 길이 $H$에 따른 편집 결과._

설정에 따라 이미지에 어색한 부분이 생기거나 프롬프트가 충분히 반영되지 않았다. 저자들은 비교한 설정 중 **$K=3$, $H=4$**를 기본값으로 썼다. 네 스텝마다 후보 세 개를 계산해 하나를 고르는 설정이다.

## 4. Limitations & Thoughts

논문에서 제시한 한계는 편집 유형에 따라 trajectory stabilization의 효과가 달라질 수 있다는 점이다. 예를 들어 색상이나 질감만 바꾸는 국소적인 편집과 객체의 형태나 자세를 크게 바꾸는 편집은 필요한 방향 변화가 서로 다를 수 있다.
Reference direction과 가장 유사한 후보가 항상 target prompt에 가장 잘 맞는 방향인 것은 아니다. 또한 선택한 방향을 오래 유지하면 timestep과 latent 상태의 변화에 대응하지 못할 수 있다.

---

**Lineage:** Flow Matching / Rectified Flow 기반 생성 → Inversion-free Flow Editing (FlowEdit) → V-HOLD

**Related review:** [IDS (CVPR 2025)](/posts/ids-review/)