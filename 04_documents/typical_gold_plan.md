# 典型例金标准：每个标签补到 50 个人工正例

**状态**：2026-12-20 用户决定，取代 gold3 第一批的编码（`prereg_gold3.md` 已记偏离）。挑选脚本 `07_recrawl_annotation/scripts/select_typical.py`，产出在 `01_data/06_validation_sets/07_typical/`。

## 1. 决定

- 不再编 GOLD3 的 737 条。已抽的 697 句原样保留、不编码、不并入典型例集，留作日后需要时的概率样本评估集。
- 现有金标准 = 旧金标准（两人共识）+ 用户已经编的句子。
- 在此基础上补最少的句子，使 15 个标签都达到 50 个人工正例。补的句子只挑典型句。

## 2. 计数口径

| 来源 | 计入什么 |
|---|---|
| 旧金标准 123 句（`count_in_quota`） | 共识标签 |
| 旧金标准其余 16 句（疑似错误 11 + v9.1 动因 5） | 只计用户 REVIEW 复核与旧共识一致的格 |
| 用户 GOLD3 已编的 22 句（20001–20022） | 用户个人标签（单人） |
| 典型例各轮 | 用户个人标签（单人） |

L1 只在 L2 非空的句子上计数：这是用户的标注做法，也是 prereg 中 L1 的主口径。

## 3. 挑选

- **候选**：冻结快照（波次 0–30，不碰 31 及以后）里模型判 L2 非空的句子；排除 GOLD3 已抽的 697 句；同文档只取一句；`dup_n_docs = 1`；目标句 20–150 字。
- **典型性分层**：依据旧金标准上的试点结果。模型 L1 置信度「高」的句子 L1 准确率 .97（30 句），没有次选 L1 的 1.00（21 句），只给一个 L2 码的 L2 精确率 .94。
  - 第 1 层：置信度高、无次选 L1、一个 L2 码；
  - 第 2 层：同上，两个 L2 码；
  - 第 3 层：置信度高但有次选 L1，或置信度中等无次选 L1，至多三个 L2 码；
  - 第 4 层：置信度中等且有次选 L1，至多三个 L2 码。
- **整数规划**（scipy milp / HiGHS）：求满足每个标签期望人工正例 ≥ 50 的最少句数，第 k 层每句计 1 + 0.5 (k − 1)，所以只有在能省句子、或典型句用完时才动用低层。约束：每家媒体在任一缺口标签的入选句里不超过 35%（另加 3 句宽限）。期望精确率：L1 第 1–2 层 .90、其余 .70；L2 单码 .85、多码 .70；L2-03 不超过 .60。

## 4. 第一轮结果（278 句，id 30001–30278）

层：第 1 层 176、第 2 层 39、第 3 层 38、第 4 层 25。L1-05 的第 1–2 层候选只有 8 句，所以多数来自第 3–4 层；L2-02 也类似。

| 标签 | 现有 | 还缺 | 本轮期望补到 |
|---|---|---|---|
| L1-01 | 12 | 38 | 38 |
| L1-02 | 8 | 42 | 42 |
| L1-03 | 34 | 16 | 19 |
| L1-04 | 19 | 31 | 31 |
| L1-05 | 17 | 33 | 33 |
| L1-06 | 15 | 35 | 35 |
| L1-07 | 11 | 39 | 39 |
| L2-01 | 45 | 5 | 14 |
| L2-02 | 9 | 41 | 41 |
| L2-03 | 16 | 34 | 34 |
| L2-04 | 21 | 29 | 30 |
| L2-05 | 27 | 23 | 23 |
| L2-06 | 33 | 17 | 49 |
| L2-07 | 47 | 3 | 59 |
| L2-08 | 31 | 19 | 19 |

下限：L1 一共缺 234 个，每句只有一个 L1，按 .90 精确率至少要 260 句。278 句已接近下限。

## 5. 流程

1. 用户在 app 的 TYPICAL 批次编第一轮。编码员看不到模型标签、入选原因和分层，呈现顺序已打乱。
2. 导出 CSV 后运行 `python select_typical.py --coded 导出.csv --round 2`：按实际人工标签重算缺口，只为仍不足 50 的标签再挑一小批（id 31001 起），排除已出现过的句子。
3. 重复，直到所有标签达到 50。被用户否定的句子（模型判正、人工判负）保留，作为码本的「近似但不是」例子。

## 6. 能支持什么、不能支持什么

**能支持：**
- 码本的锚点例句（定义 + 典型例 + 编码规则；Mayring 2000、2014，依据原型理论）。
- few-shot 示例库与合成插补的种子（Timoneda 2026：每类至少约 50 条人工样例；Su et al. 2023：按代表性和多样性挑选要标注的样例，比随机挑选更省标注量）。
- 「模型在清楚的句子上是否与人一致」这类底线检验（Halterman & Keith 2026 的行为测试思路）。

**不能支持（要写进论文的局限）：**
- **语料层面的精确率、召回率、F1**，包括导师的 .80 门槛。只选典型句会高估准确率（谱偏倚：Lijmer et al. 1999 的病例–对照设计相对诊断比值比为 3.0）；去掉难句同样会抬高指标（Gordon et al. 2021）。
- **召回率**。候选全部来自模型判正的句子，模型漏掉的正例不可能进入样本（部分验证偏倚，Begg & Greenes 1983）。
- **流行率校正 / DSL / PPI**。这些方法要求金标准的入样概率已知且大于零（Egami et al. 2023）；有目的挑选的句子没有入样概率。
- **人际信度**。目前是单人标签。金标准质量直接影响验证结论（Song et al. 2020）；典型句上两人一致应当很高，建议合作者至少独立编随机 25% 的典型句（约 70 句），报告 α。

需要语料层面的 F1 时，再编 GOLD3 已抽的 697 句（或按层随机再抽一个子样本），按 `prereg_gold3.md` 第 4 节执行。

## 参考文献

- Begg, C. B., & Greenes, R. A. (1983). Assessment of diagnostic tests when disease verification is subject to selection bias. *Biometrics*, 39(1), 207–215.
- Egami, N., Hinck, M., Stewart, B. M., & Wei, H. (2023). Using imperfect surrogates for downstream inference: Design-based supervised learning for social science applications of large language models. *NeurIPS 2023*. arXiv:2306.04746.
- Gordon, M. L., Zhou, K., Patel, K., Hashimoto, T., & Bernstein, M. S. (2021). The disagreement deconvolution: Bringing machine learning performance metrics in line with reality. *CHI 2021*. doi:10.1145/3411764.3445423.
- Halterman, A., & Keith, K. A. (2026). Codebook LLMs: Evaluating LLMs as measurement tools for political science concepts. *Political Analysis*, 34, 188–204.
- Krippendorff, K. (2011/2013). 信度样本应覆盖全部类别，稀有类别用分层抽样。*Content Analysis*（第 3 版）。
- Lijmer, J. G., et al. (1999). Empirical evidence of design-related bias in studies of diagnostic tests. *JAMA*, 282(11), 1061–1066.
- Mayring, P. (2000). Qualitative content analysis. *FQS*, 1(2); Mayring, P. (2014). *Qualitative Content Analysis: Theoretical Foundation, Basic Procedures and Software Solution*.
- Pangakis, N., Wolken, S., & Fasching, N. (2023). Automated annotation with generative AI requires validation. arXiv:2306.00176.
- Poms, F., et al. (2021). Low-shot validation: Active importance sampling for estimating classifier performance on rare categories. *ICCV 2021*. arXiv:2109.05720.
- Song, H., Tolochko, P., Eberl, J.-M., et al. (2020). In validations we trust? The impact of imperfect human annotations as a gold standard on the quality of validation of automated content analysis. *Political Communication*, 37(4), 550–572.
- Su, H., et al. (2023). Selective annotation makes language models better few-shot learners. *ICLR 2023*. arXiv:2209.01975.
- Timoneda, J. C. (2026). The synthetic imputation approach. *Political Analysis*. doi:10.1017/pan.2026.10057.
