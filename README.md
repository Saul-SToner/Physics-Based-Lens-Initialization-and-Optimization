# 基于 Zemax 自动化仿真的光学优化结果预测与规则决策研究

**阶段性研究归档：双透镜算例的规则复现、终点预测与负结果。**

> 结题状态：阶段性研究完成（2026-11-19）｜原论文完整数值复现：**未成功**｜本仓库不追踪任何 Zemax 二进制处方文件

本仓库归档围绕 *Crystals* 2022, 12, 1206（"Lens Design Method Prediction of Local Optimization Algorithm by Using Deep Learning"）展开的工作：近轴初始设计复现、OpticStudio 三条由粗到细优化规则的自动化实现、700 套随机处方的批量标签、两个随机森林终点模型，以及 337 套全新处方的单次留出验证。

需要先说明：**这不是一次成功的论文复现**。近轴层与分析解一致，但论文给出的 14.44850 / 12.49450 mm 布局长度没有被复现；规则终点、评价函数与 Rule 3 的执行顺序均为本工作的显式假设。**也不宣称规则选择能提高成功率**——独立验证得到的是负结果。仓库的价值在于可追溯的自动化平台、可复算的数据与明确的失败边界。

---

## 一、项目背景

论文提出的流程是：以双透镜近轴解为初始结构，用"先缩孔径后扩视场"（Rule 1）、"先扩视场后缩孔径"（Rule 2）和交互式 Rule 3 三条由粗到细的规则驱动 Zemax 局部优化，再用深度学习预测哪条规则更适合给定初始结构。

论文未公开完整评价函数、DLS 预算与 Rule 3 的失败轮转方式，因此"复现论文"本身不可直接判定。本工作把任务改写为四个可判定问题：

1. 近轴初始设计能否被精确复现？
2. 偏差来自论文、近轴求解器，还是 OpticStudio 建模？
3. 三条规则的终点是否可区分、可学习？
4. 能否在可接受成本下批量取得可信标签？

工作顺序由此确定为：先立基准 → 再定位偏差 → 再冻结协议 → 再放大样本 → 最后才谈学习。

---

## 二、研究内容与主要结果

| 研究内容 | 关键结果 | 主要证据 |
| --- | --- | --- |
| Zemax 自动化优化平台 | 参数化建模、三规则引擎、几何与共轭验收、失败回载、后台批处理；8 并行与串行结果零差值 | `p1_engine.py`、`background_batch.py`、`ray_p1_stress_8_v2/` |
| V2 机器学习模型 | 600 条规则条件样本，分组五折：F/# MAE 26.09、R² 0.659；视场 MAE 0.357°、R² 0.817 | `ml_rule_regression_200_v2/` |
| 337 套独立处方验证 | Case 201–537 单次留出：F/# MAE 23.76、R² 0.681；视场 MAE 0.377°、R² 0.798 | `third_batch_pilot_100_validation_v1/`、`third_batch_followup_237_validation_v1/` |
| Rule 2 异常机制分析 | 31/31 个 F/#=500 终点均为"视场先停、孔径未启动"，属流程删失边界 | `rule2_stage_switch_mve_v1/mechanism_audit.json` |
| Rule 2 阶段切换研究 | 9/10 有所降低，其中 8/10 明显改善；但 0/10 优于 Rule 3，作为负结果归档 | `rule2_stage_switch_mve_v1/report.md` |

另有支撑性工作：近轴求解器与几何校验、随机处方生成与去重、全局处方登记、算力与内存归因、后台守护与断点续跑。

---

## 三、核心结论

1. **可以用自动化仿真生成机器学习数据。** 批量引擎在 8 并行下与串行结果零差值，最低可用内存约 1.01 GiB；两批共 600 条规则条件标签可复算。
2. **模型能对 F/# 与视场终点进行一定程度的预测。** V2 在全新 337 套上 F/# R² 0.681、视场 R² 0.798；误差结构稳定，长尾主要来自 F/#=500 端点与 Rule 2。
3. **预测结果并不必然带来更好的规则选择。** 冻结策略相对固定 Rule 3 的平均 gap 差：先导 100 套 −0.0417（区间 [−0.0802, −0.0116]），后续 237 套 −0.0041（区间 [−0.0601, 0.0620]），合并 337 套 −0.0153（区间约 [−0.0571, 0.0324]）；三次达标率均无差异。
4. **Rule 2 的 F/#=500 主要由优化流程截断产生。** 阶段切换后 9/10 有所降低，其中 8/10 明显改善（降至 37.12–107.34）；Case 132 仅从 500 降至 494.61，Case 115 保持 500。
5. **简单阶段切换没有超越固定 Rule 3。** 平均 gap 高 3.00，平均总耗时 513 s 对 323 s，因此不作为正式规则。

---

## 四、方法概述

### 4.1 近轴初始设计

物像与光瞳均要求共轭，用 ABCD 矩阵求解两片对称薄透镜的间距与光焦度：

```text
A = M,  B = 0,  D = 1/M      （物像共轭）
B = 0                         （光瞳共轭）
c1 = -c2,  n = 1.5            （对称薄透镜）
K = (n - 1)(c1 - c2)          （光焦度）
```

论文输入 `(-2.704, 1.9055, -1.643, 105.436, -3.463)` 对应 `(l1, l2′, 入瞳 l1, 出瞳 l2′, M)`，求解结果：

| 量 | 数值 |
| --- | --- |
| 镜间距 d12 | 8.684220845 mm |
| 透镜光焦度 k1 / k2 | 0.461541 / 0.074075 mm⁻¹ |
| 有效焦距 EFL | 4.18908 mm |
| 曲率半径 | ±2.166653 mm、±13.499921 mm |
| 物像、放大率、光瞳残差 | 均在 1e-9 量级 |

### 4.2 OpticStudio 规则实验

| 项目 | 设定 |
| --- | --- |
| 波长 | 0.587 µm（d 线） |
| 材料 | 模型玻璃 n=1.5、Vd=60 |
| 初始条件 | F/500、1°（Rule 1/2 共用起点） |
| 目标 | F/20、5° |
| 视场 | 0、0.707×u、u |
| MTF 门槛 | 0.50 f_max > 0.30；0.43 f_max > 0.40；0.35 f_max > 0.50 |
| 验收 | 几何净间隙、物像/放大率/光瞳残差、三视场 MTF 同时通过 |

冻结后的规则基线：Rule 1 终点 F/20 @ 2.5926°，Rule 2/3 终点 F/27.1114 @ 5°。首轮 100 套中三规则成功率 18% / 22% / 22%，78 套三规则全失败；Rule 2 与 Rule 3 有 86 套规格完全平局。

### 4.3 冻结与独立验证

- 协议、脚本哈希、运行参数、模型清单均在实验前落盘，见 `opticstudio_workflow_freeze_v1.json`、`model_protocol_freeze_batch1_to_batch2_v1.json`。
- 前 200 套（Case 1–200）用于建模；第三批 500 套（Case 201–700）先行冻结预测，再逐段解盲。
- 201–537 共 337 套已完成单次验证；538–700 共 163 套保持封存，不因结题解锁。
- 验证结果只用于报告，不用于回改模型或策略。

### 4.4 机器学习

输入为处方参数与物理派生无量纲量（间距/EFL、功率比、物像距/EFL 等），输出为三条规则的终点 F/# 与视场角。模型为随机森林回归，按处方分组五折交叉验证；最终模型 `RF/raw9, leaf=1` 在第二批 100 套留出集上 F/# MAE 34.02，在第三批 337 套上 MAE 23.76。

---

## 五、仓库结构

```text
crystals-12-01206/
├── two_lens.py, lens_geometry.py           # 近轴求解与几何可行性
├── validate_two_lens.py, test_validate_two_lens.py
├── analyze_opticstudio.py, compare_opticstudio.py
├── optimize_opticstudio_rules.py            # Rule 1/2 推进引擎
├── optimize_opticstudio_rule_3.py           # Rule 3 复现实现（显式假设）
├── p1_engine.py, run_p1.py                  # 参数化建模与单次实验入口
├── background_batch.py, budget_batch.py     # 批量执行、预算适配与守护
├── generate_random_prescriptions.py         # 确定性随机处方生成
├── prescription_registry.py                 # 全局处方登记与去重
├── build_feature_dataset.py                 # 特征与标签构建
├── run_ml_v2_200.py                         # V2 模型训练与折分
├── run_rule_regression_followup.py          # 200 套重训与误差结构
├── run_stage_aware_f_number_v1.py           # 阶段感知模型（已否决）
├── prepare_third_batch_validation.py        # 第三批预注册与冻结
├── evaluate_third_batch_pilot_100.py        # 201–300 单次解盲
├── evaluate_third_batch_followup_237.py     # 301–537 后续验证
├── run_rule2_stage_switch_mve.py            # Rule 2 机制与干预实验
├── analyze_rule_discriminability.py         # 规则可区分性
├── diagnose_budget_limits.py                # 停止机制重放
├── audit_prescription_duplicates.py         # 指纹去重审计
├── random_candidates_700/                   # 700 套候选处方
├── p1_random_3_v1/                          # 9 组联调
├── feature_engineering_100_v1/              # 特征、标签、质量检查
├── rule_discriminability_100_v1/            # 可区分性报告
├── budget_diagnosis_100_v1/                 # 300 组轨迹重放
├── ml_rule_regression_200_v2/               # V2 模型与指标
├── ml_v2_oof_error_decision_analysis/       # OOF 决策可行性
├── third_batch_validation_freeze_v1/        # 1500 条冻结预测
├── third_batch_pilot_100_validation_v1/     # 先导 100 套验证
├── third_batch_followup_237_validation_v1/  # 后续 237 套验证
├── rule2_stage_switch_mve_v1/               # 机制审计与切换实验
├── prescription_registry/                   # 全局登记库
├── OPTIMIZATION_PROTOCOL.md                 # 光学协议与重建假设
├── BACKGROUND_RUNNER.md                     # 后台执行与恢复约定
├── 阶段性结题报告.md                        # 结题报告
├── 思考流程.md                              # 判断链与自我修正记录
└── 工作历程技术分析.md                      # 逐阶段技术分析
```

`.venv-background/`、`background_runs/`、`__pycache__/` 与所有 `*.zmx` / `*.ZDA` 均由 [.gitignore](.gitignore) 排除；归档 ZIP 也不进入版本库。

---

## 六、环境与安装

已验证环境：Windows、Python 3.13.1。OpticStudio 实验还需要本机安装 Zemax 与有效 ZOS-API 许可，仓库不包含该软件。

```powershell
# 机器学习与数据分析
python -m pip install -r requirements-ml.txt

# OpticStudio 自动化（需 ZOS-API）
python -m pip install -r requirements-optimization.txt

# 后台批处理（含 psutil 与 ray）
python -m pip install -r requirements-background.txt

# 外部 RayTracing 校验（可选）
python -m pip install -r requirements-validation.txt
```

`ZOSPy` 与 `lib-zemax-programming` 以 submodule 形式引用，仅作 API 参考，不参与主流程运行。

常用入口：

```powershell
# 近轴设计自检
python -c "from two_lens import design_two_lens; print(design_two_lens(-2.704, 1.9055, -1.643, 105.436, -3.463))"

# 单次 OpticStudio 实验（需替换为本机 ZOS-API 安装路径）
python run_p1.py "C:\Program Files\Zemax OpticStudio" output_dir

# 单元测试（不含需要可选依赖的两个模块）
python -m pytest test_ml_v2_200.py test_rule_regression_v1.py test_prescription_registry.py -q
```

---

## 七、数据规模与标签

| 项目 | 数量 |
| --- | --- |
| 候选处方（确定性生成） | 700 |
| 已建模处方 | 200 |
| 规则条件标签（200 × 3） | 600 |
| 独立验证处方 | 337（Case 201–537） |
| 封存处方 | 163（Case 538–700） |
| 指纹重复 | 0（4950 个结构对中最近相对距离 0.0201） |

标签定义为每条规则实际到达的 F/# 与视场角，而非"成功/失败"单一类别。原因是 78% 的处方三规则全失败、Rule 2 与 Rule 3 大量平局，唯一三分类真值不成立；因此同时保留成功集合、规格 Pareto 集合与请求循环最少集合。

---

## 八、验证记录

| 检查 | 结果 |
| --- | --- |
| 单元测试（2026-11-28） | 52 通过、0 失败、2 条警告 |
| 未收集的测试模块 | `test_validate_two_lens.py` 缺 `raytracing`；`test_background_batch.py` 缺 `psutil` |
| 8 并行与串行数值一致性 | 零差值（历史冻结记录） |
| 冻结与单次解盲 | 协议、预测与标签均先冻结后读取 |
| 模型加载 | scikit-learn 1.9.1 训练、1.8.0 加载，存在版本警告，预测校验通过 |

未重新跑完整光学实验；本表只反映当前机器可执行的离线检查。历史数值以各目录中的 JSON 与报告为准。

---

## 九、适用范围与局限

- **不是论文复现成功。** 近轴层一致，但布局长度 14.44850 / 12.49450 mm 未复现；A 组近轴焦点 7.655 mm 与像面 1.4055 mm 错位，初始 RMS 光斑 106.65 µm，根因是"薄透镜处方直接当作 1 mm 厚平板 + 固定像面"的建模方式。
- **厚度与半口径固定。** 当前协议固定 t1=t2=1 mm、半口径 1 mm，未做放开实验，因此不能排除它们对布局与失败率的影响。
- **评价函数是重建的。** MTF、PARY、PMAG、EXPP 的目标与权重由本工作设定，不是论文原始 merit。
- **Rule 3 顺序是假设。** 论文未给出首步顺序与失败轮转方式。
- **预算实验未完成。** `background_runs/budget_52_5_11_v1` 仅 3/27 有结果，`state.json` 仍为 `running`、`completed=2`，决定不再补跑。因此**不得宣称"失败与 DLS 预算无关"已被证明**；预算不足仍是未排除的替代解释。
- **封存数据不可用作确认证据。** Case 538–700 未解盲，不得因结题而解锁。
- **因果世界模型不在本仓库范围。**

---

## 十、归档与进一步阅读

- [阶段性结题报告.md](阶段性结题报告.md)：结题定位、成果清单、未完成事项与资产说明。
- [思考流程.md](思考流程.md)：判断如何形成、被推翻与修正，含可推翻条件。
- [工作历程技术分析.md](工作历程技术分析.md)：逐阶段技术分析与数值对照。
- [OPTIMIZATION_PROTOCOL.md](OPTIMIZATION_PROTOCOL.md)：光学协议、冻结参数与重建假设。
- [BACKGROUND_RUNNER.md](BACKGROUND_RUNNER.md)：后台执行、恢复与通知约定。
- `archive_manifest.json`：归档清单、排除规则、文件统计与关键资产 SHA-256。

完整归档包 `project_archive_20261119.zip`（43.4 MB，10,706 个文件）保存在本地，不进入 Git；其 SHA-256 记录在 `archive_manifest.json`，可用于校验。Zemax 二进制处方与第三方依赖不在归档内，可由源码、冻结参数与依赖清单重建。

**说明**：本仓库为个人研究与 AI 辅助整理归档。所有光学结论仅在存在冻结记录、日志或可复算 JSON 支持时给出；未知或未验证的数值不会被补全为确定值。论文引用：

> *Lens Design Method Prediction of Local Optimization Algorithm by Using Deep Learning*. Crystals 2022, 12, 1206.
