---
title: "[Paper Review] Identity-preserving Distillation Sampling by Fixed-Point Iterator (CVPR 2025)"
date: 2026-12-07 13:00:00 +0900
categories: [Paper Review, Diffusion]
tags: [diffusion, image-editing, score-distillation, cvpr2025]
math: true
media_subpath: /assets/img/posts/ids/
---

[Paper (arXiv)](https://arxiv.org/abs/2502.19930)

> **TL;DR**
> IDS는 DDS가 무작위 Gaussian noise로 편집 gradient를 계산하던 과정을, FPR로 얻은 guided noise를 사용하는 방식으로 바꿔서 편집 중에도 원본 이미지의 identity를 지킨다.
{: .prompt-info }

## 1. Overview

### Problem
![Figure 4](fig4.png)
_같은 편집 지시에도 DDS는 자세와 구조가 바뀌지만, IDS는 원본의 모습을 유지한다._

이 논문은 이미지 편집 과정에서 부정확한 text-conditioned score로 인해 원본 이미지의 **identity**(구조, 자세 등)가 손실되는 문제를 해결하고자 한다.

### Limitation
기존에는 **Delta Denoising Score**(DDS)를 사용해 source와 target의 score 차이를 이용하여 이미지를 편집했지만, 원본 이미지의 자세와 구조를 완전히 보존하지 못했다. 편집이 반복될수록 부정확한 gradient가 누적되기 때문이다.

### Cause
![Figure 3](fig3.png)
_고양이를 돼지로 편집한 뒤 다시 고양이로 되돌려 본 결과. DDS는 원래 고양이로 돌아오지 못하고, IDS는 돌아온다. 편집 중에 오차가 쌓였다는 뜻이다._

저자는 이 부정확한 gradient의 근본 원인을 noise 예측의 불일치에서 찾는다. 같은 noisy latent와 prompt에 대응할 수 있는 원본 이미지가 여러 개 존재할 수 있어서, 모델이 예측한 noise가 실제로 주입한 noise와 일치하지 않을 수 있다.

그렇다면 예측 noise와 실제 noise를 일치시킬 수는 없을까?

### Idea
그래서 저자는 **Fixed-Point iterative Regularization**(FPR)을 제안한다. FPR은 source noisy latent를 반복적으로 최적화해서 posterior mean이 원본 latent에 가까워지도록 만들고, 그 결과로 **guided noise**를 얻는다. 이 guided noise를 쓰면 신뢰할 수 있는 score distillation gradient를 얻을 수 있어, 2D와 3D 편집 모두에서 원본의 구조와 자세 같은 identity를 보존할 수 있다.

> **posterior mean이란?**
> noisy latent와 모델이 예측한 noise로부터 한 번에 거꾸로 추정한 "원본 latent"라고 생각하면 된다. FPR의 목표는 이 추정값이 실제 원본과 같아지도록 만드는 것이다.
{: .prompt-tip }

## 2. Method

### Overall Structure
![Figure 2](fig2.png)
_왼쪽 FPR 박스가 inner loop, 오른쪽이 outer loop다._

IDS는 두 개의 loop로 동작한다. 안쪽 loop인 FPR이 guided noise를 만들고, 바깥쪽 loop인 IDS가 그 noise를 사용해 target을 편집한다.

### FPR (Inner Loop)
FPR은 source noisy latent를 직접 최적화해서 guided noise를 만드는 단계다.

![Algorithm 1](algorithm1.png){: w="500" }
_Algorithm 1. Fixed-point Regularization (FPR)_

1. Diffusion model에 source noisy latent, timestep, source prompt를 입력해 예측 noise를 얻는다.
2. 이 예측 noise로 계산한 posterior mean과 실제 원본 latent 사이의 FPR Loss를 계산한다.
3. Backpropagation을 통해 source noisy latent를 최적화하고, 여기서 guided noise를 추출한다.

### IDS (Outer Loop)
IDS는 FPR이 만든 guided noise로 실제 편집을 수행하는 단계다.

$$
\nabla_\theta \mathcal{L}_{\text{IDS}} = \mathbb{E}_{t,\epsilon}\left[\left(\epsilon^{\omega}_{\phi}(\mathbf{z}^{\text{trg}\ast}_t, y^{\text{trg}}, t) - \epsilon^{\omega}_{\phi}(\mathbf{z}^{\text{src}\ast}_t, y^{\text{src}}, t)\right)\frac{\partial \mathbf{z}^{\text{trg}}}{\partial \theta}\right]
$$

1. FPR에서 추출한 guided noise를 source latent와 target latent에 똑같이 적용한다.
2. 각각 source prompt와 target prompt를 조건으로 예측 noise를 계산한다.
3. 두 예측값의 차이로 만든 gradient를 이용해 target latent를 최적화한다.

> DDS와 비교하면 달라진 곳은 1번 하나뿐이다. DDS는 여기서 무작위 Gaussian noise를 쓰고, IDS는 FPR로 다듬은 guided noise를 쓴다. 위 식에서 $$\mathbf{z}_t$$에 붙은 $$\ast$$가 바로 그 차이다.
{: .prompt-tip }

## 3. Experiments

### Setup
- **Datasets**: 2D 편집은 LAION-5B, IP2P / 3D 편집은 Synthetic NeRF, LLFF
- **Baselines**: 2D 편집은 P2P, PnP, DDS, CDS / 3D 편집은 DDS, CDS
- **Metrics**: LPIPS, IoU, Background PSNR, CLIP Score, User Preference Rate, GPT Score

### Results
IDS는 편집을 하면서도 원본의 identity를 기존 방법보다 더 잘 보존했다.

Quantitative 실험에서 IDS는 기존 방법보다 원본 이미지의 identity를 효과적으로 보존했고, 3D 편집에서도 우수한 text alignment와 사용자 선호도를 얻었다.

Qualitative 실험에서는 IDS가 target prompt의 요구를 반영하면서도 원본 이미지의 구조, 자세, 그리고 편집 대상이 아닌 영역을 잘 보존하는 모습을 보여주었다.

### Ablation
FPR의 설정값이 편집 성능에 어떤 영향을 주는지 분석했다. FPR의 반복 횟수와 regularization scale에 따른 성능 변화를 비교했고, optimization step이 늘어나도 오차가 누적되지 않는다는 점을 검증했다.

## 4. Limitations & Thoughts
IDS의 한계는 크게 두 가지다.

첫째, FPR이 source 쪽 정보만 사용하고 target prompt 정보는 반영하지 않는다. 그래서 원본을 지키는 데는 강하지만, CLIP score가 다른 방법보다 낮고 복잡한 prompt에서는 편집에 실패하기도 한다.

<!-- Figure 8을 올렸다면 이 줄과 맨 아래 닫는 줄을 지우세요.
![Figure 8](fig8.png)
_복잡한 prompt에서의 실패 사례._
-->

둘째, 매 iteration마다 FPR을 돌리기 때문에 연산 비용이 추가된다.

> **내 생각**
> (여기에 생각을 한두 문장 적기)
{: .prompt-info }
