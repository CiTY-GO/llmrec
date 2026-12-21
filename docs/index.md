---
layout: home

hero:
  name: LLMRec 学习站
  text: 从序列召回到语义 ID 生成
  tagline: 理论去小麦书和 torch-rechub，这里记录 TencentGR-1M 上能复现的实战：五个坑、双口径评测、10–20 轮实测曲线。
  actions:
    - theme: brand
      text: 从路线图开始
      link: /guide/00-roadmap
    - theme: alt
      text: 直接看实验结果
      link: /guide/08-results

features:
  - title: 学习路径
    details: 10 章，但只写这个仓库用得上的部分：分母口径、实现边界、真跑出来的坑。
    link: /guide/00-roadmap
    linkText: 进入路径
  - title: 阅读笔记
    details: 读书、读论文时自己写的笔记。每篇只留三段：讲了什么、拿走的三点、没看懂或想验证的——最后一段最重要。
    link: /reading/
    linkText: 看笔记
  - title: 实验结果
    details: 20 轮 × 双口径的交互曲线（含 ep10 续训分界）、test 最佳轮、10 轮 vs 20 轮对照、与公开水位的距离，以及为什么 strict 的上限就是覆盖率。
    link: /guide/08-results
    linkText: 看结果
  - title: 术语表
    details: HR@K / NDCG@K / Score / coverage / strict / pool_only / SID / RQ-VAE / InfoNCE / COW 等术语速查。
    link: /reference/glossary
    linkText: 查术语
  - title: 外部资源导读
    details: 小麦书、torch-rechub、官方论文与数据集卡、baseline 仓库、GRID、RecBole、ACM 综述——按"先读什么"排序。
    link: /reference/external
    linkText: 看资源
---

## 本站是什么、不是什么

**是**：一份 TencentGR-1M 的实战复现记录——五个"不报错的坑"、strict / pool_only 双口径、
10 到 20 轮的实测曲线，每个数字都能指回 `docs/NOTES_*.md` 的具体小节。
另外还有一页[模型解剖](/guide/10-model-anatomy)：把官方 baseline 的 259.7M 个参数拆到每一层，
看清 99.99% 的参数其实都在 embedding 表里。

**不是**：又一本推荐系统教材。协同过滤推导、Transformer 结构、生成式推荐范式这些内容，
本站不重写，只在 [01](/guide/01-recsys-101) / [02](/guide/02-semantic-id) 两章里做导读，
正文交给[外部资源](/reference/external)。

## 当前进度

<div class="progress-grid">
  <div class="progress-item">
    <div class="progress-item__title">已完成 · 官方 baseline 跑满 20 轮</div>
    <p>TencentGR-1M 上 20 轮双口径结果齐全，test 最佳轮 ep19：pool_only NDCG@10 = <strong>0.018200</strong>、HR@10 = 0.038097；strict NDCG@10 = 0.014696、HR@10 = 0.030762。<code>docs/NOTES_official_1m.md</code> §8.6</p>
  </div>
  <div class="progress-item">
    <div class="progress-item__title">已完成 · 三处实现修复</div>
    <p>每轮恢复训练用户集、候选编码与训练侧对齐、候选按 <code>retrieval_id</code> 对齐，三项都有逐元素验收。</p>
  </div>
  <div class="progress-item">
    <div class="progress-item__title">已收敛 · 差距在容量不在轮数</div>
    <p>valid pool_only NDCG@10 从 ep13 起在 <strong>0.0187–0.0201</strong> 平台震荡；10 → 20 轮 test 只涨 <strong>+1.86%（+0.00033）</strong>，落在噪声带内。这套 1 层 1 头 hidden 32 的上限是 valid ≈ 0.0199 / test ≈ 0.0182，再续训也不会明显更高。</p>
  </div>
  <div class="progress-item">
    <div class="progress-item__title">待开 · 容量实验 / 语义 ID 生成</div>
    <p>hidden 32→64、1→2 层等容量实验与特征工程属<strong>改口径</strong>，要单独立项、单独记录，不能与官方基线数字混排；RQ-VAE 目前只完成「造码」，码序列自回归生成未实现。</p>
  </div>
</div>

## 怎么用这个站

- **第一次来**：读 [00 学习路线图](/guide/00-roadmap)，按四阶段走，每章末尾的验收清单能自查。
- **只想看数字**：[08 实验结果与水位](/guide/08-results) —— 记得先看口径，strict 与 pool_only 不是同一件事。
- **想补理论**：[外部资源导读](/reference/external) —— 小麦书、torch-rechub、官方论文/数据集卡、baseline 仓库，按顺序排好了。
- **想看读过的书和论文**：[阅读笔记](/reading/) —— 每篇只留三段，重点在「没看懂或想验证的」。
- **卡在某个 bug 上**：[07 排查手册](/guide/07-debug-playbook) 的五个坑几乎覆盖了「指标看起来还行但其实什么都没学到」的全部常见原因。
- **要复现**：[常用命令速查](/reference/commands)。

## 两条边界，先说清楚

1. 本站所有笔记类内容（`docs/NOTES_fixes.md`、`docs/NOTES_official_1m.md`）保持原文不动，站点只做入口说明，原文在 [原始记录](/notes/) 里可直接读。
2. 仓库自研实现（1k 样本、Recall@K）与官方 baseline（1M、HR@10/NDCG@10）的**数据、模型、候选池、指标定义全都不同，数字不可互比**。这句话在 README 第 5 节和笔记第 1 节各写了一遍。
