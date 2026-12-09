---
title: "[Paper Review] V-HOLD: Stabilizing Flow Trajectories to Rethink the Edit–Preservation Trade-off (ECCV 2026)"
date: 2026-12-09 12:00:00 +0900
categories: [Diffusion, Image Editing]
tags: []
math: true
media_subpath: /assets/img/posts/V-HOLD/
---

[Paper (arXiv)](https://eccv.ecva.net/virtual/2026/poster/5540)

> 
{: .prompt-info }

## 1. Overview

### Problem
이미지 편집 과정에서 발행하는 trajectory instability로 인해 원본 이미지의 정보가 손실되는 문제와 edit-preservation trade-off를 개선하고자 한다.

### Limitation
편집 방향을 반복적으로 재계산하는 과정에서 업데이트 방향과 크기가 불안정하게 변하여 원본 이미지의 정보가 손실될 수 있다.

### Cause
매 step마다 stochastic perturbation을 다시 샘플링하여 편집 방향을 추정하므로 추정 오차가 반복적으로 발생하고 trajectory instability로 이어질 수 있다.

### Idea
여러 편집 방향 후보 중 reference direction과 가장 일관된 후보를 선택하고, 이를 여러 integration step 동안 유지하여 trajectory를 안정화한다.

## 2. Method
### Overall Structure

## 3. Experiments
### Setup
### Results
### Ablation

## 4. Limitations & Thoughts

> **내 생각**
> 
{: .prompt-info }