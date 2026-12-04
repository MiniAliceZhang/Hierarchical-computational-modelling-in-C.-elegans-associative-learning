# Thesis figure/table traceability

Each row maps a thesis figure/table to its code, derived data and raw-data source.
`manual` means a schematic or conceptual table with no plotting/computation code.

| ID | Type | Content | Code | Derived data | Raw data | Notes |
|---|---|---|---|---|---|---|
| 1.1 | figure | 经典条件反射与操作条件反射示意 | manual: figures/source/fig1-1-2_PavlovDogSinixBox.png; figures/source/thesis_figures_source.pptx | figures/reference/fig1-1-2_PavlovDogSinixBox.png | none | (a) adapted from Byrne 2013 chapter [17]; (b) Wikimedia Commons [18] |
| 1.2 | figure | 线虫趋盐联合学习实验示意 | manual: figures/source/fig1-3_WormChemotaxis_v2.pdf | figures/reference/fig1-3_WormChemotaxis_v2.pdf | none | schematic; editable source in thesis_figures_source.pptx |
| 1.1 | table | RW 与 KRW 价值表征比较 | manual: tables/MANUAL_TABLES.md | none | none | literature synthesis; no numerical data |
| 1.2 | table | 线虫趋盐环路层级与节点 | manual: tables/MANUAL_TABLES.md | none | none | literature synthesis; references listed in thesis |
| 1.3 | table | 研究空白与本文对应 | manual: tables/MANUAL_TABLES.md | none | none | conceptual table |
| 2.1 | figure | 训练条件与测试流程 | manual; label-only archived script fix_8h_labels.py | figures/reference/fig1_task_design.png | none | schematic; no plotting code |
| 2.2 | figure | 90 min 个体真实轨迹 | code/figures/make_ch2_real_figs.py:plot_trajectory_grid | figures/reference/fig2-2_WormTraj_2x3_labels.png; figures/generated/fig2-2_WormTraj_2x3_reproduced.* | E:\ZHY\code\AssociativeModel\cal\experimental data\<1g-1h\|1g-4h\|1g-end\|5g-1h\|5g-4h\|5g-end>\**\*_second_clear.csv (+ *_rectangle_info.csv) -> condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | final thesis layout/labels assembled manually |
| 2.3 | figure | 真实轨迹的 CTX 分布 | code/figures/make_ch2_real_figs.py:plot_ctx; code/core/SaveFeatures.py | figures/reference/fig3_real_ctx_distribution.png; figures/generated/fig2-3_real_ctx_reproduced.*; V13/PER_WORM_FEATURE_TABLE.csv | E:\ZHY\code\AssociativeModel\cal\experimental data\<1g-1h\|1g-4h\|1g-end\|5g-1h\|5g-4h\|5g-end>\**\*_second_clear.csv (+ *_rectangle_info.csv) -> condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | final significance brackets/annotations manual |
| 2.4 | figure | 各组离中线距离随时间变化 | code/figures/make_ch2_real_figs.py:plot_midline; code/core/SaveFeatures.py | figures/reference/fig2-3_MidDist.png; figures/generated/fig2-4_MidDist_reproduced.* | E:\ZHY\code\AssociativeModel\cal\experimental data\<1g-1h\|1g-4h\|1g-end\|5g-1h\|5g-4h\|5g-end>\**\*_second_clear.csv (+ *_rectangle_info.csv) -> condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | final labels manually adjusted |
| 2.5 | figure | 真实轨迹、速度、角速度变化 | code/figures/make_ch2_real_figs.py:plot_example; code/core/SaveFeatures.py | figures/reference/fig2_trajectory_speed.png; figures/generated/fig2-5_trajectory_speed_reproduced.* | E:\ZHY\code\AssociativeModel\cal\experimental data\<1g-1h\|1g-4h\|1g-end\|5g-1h\|5g-4h\|5g-end>\**\*_second_clear.csv (+ *_rectangle_info.csv) -> condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | example worm/condition set by CLI arguments |
| 2.6 | figure | 模型拟合流程 | manual: figures/source/fig5_fitting_pipeline_v4.pdf | figures/reference/fig5_fitting_pipeline_v4.pdf | none | schematic |
| 2.7 | figure | 损失计算流程 | manual: figures/source/fig6_loss_computation_v4.pdf; logic in code/core/DistributionOverlapDecision.py | figures/reference/fig6_loss_computation_v4.pdf | none | schematic |
| 2.1 | table | 训练条件与测试安排 | code/tables/make_thesis_tables.py:table2_1_conditions | tables/generated/table2_1_conditions.csv | none | experimental design table |
| 2.2 | table | 三组样本量与前 12 min 行为特征 | code/tables/make_thesis_tables.py:table2_2_samples; code/core/SaveFeatures.py | tables/generated/table2_2_samples.csv; V13/PER_WORM_FEATURE_TABLE.csv | E:\ZHY\code\AssociativeModel\cal\experimental data\<1g-1h\|1g-4h\|1g-end\|5g-1h\|5g-4h\|5g-end>\**\*_second_clear.csv (+ *_rectangle_info.csv) -> condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | Real Data rows only |
| 2.3 | table | 单条模拟轨迹生成步骤 | code/tables/make_thesis_tables.py:table2_3_simulation_steps; code/core/DistributionOverlapDecision.py:simulate_single_particle | tables/generated/table2_3_simulation_steps.csv | none | algorithm description |
| 2.4 | table | 模型参数与搜索范围 | code/tables/make_thesis_tables.py:table2_4_parameter_ranges; code/core/DistributionOverlapDecision.py:search_space | tables/generated/table2_4_parameter_ranges.csv | none | search-space description |
| 2.5 | table | 模型评价指标及解释 | code/tables/make_thesis_tables.py:table2_5_metrics; code/core/DistributionOverlapDecision.py; code/core/AnalyzeFitResults_V13.py | tables/generated/table2_5_metrics.csv | none | metric definitions |
| 3.1 | figure | 四个模型最终拟合损失与 5 折留出损失 | code/figures/make_results_figs_v13_v2.py:plot_loss_comparison | figures/reference/fig3_loss_comparison.pdf; V13/ALL_CONDITIONS_results.csv; V13/CV_ALL_FOLDS_results.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | final fit + 5-fold CV |
| 3.2 | figure | 四个模型 5 折留出损失箱线图 | code/figures/make_ch3_expansion_figs.py:fig_fold_loss | figures/reference/fig3_fold_loss.pdf; V13/CV_ALL_FOLDS_results.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | 5-fold test folds |
| 3.3 | figure | 留出损失分解 | code/figures/make_ch3_expansion_figs.py:fig_loss_decomposition | figures/reference/fig3_loss_decomposition.pdf; V13/CV_ALL_FOLDS_results.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | weighted Wasserstein terms + CTX penalty |
| 3.4 | figure | 真实数据与四个模型的轨迹对比 | code/figures/make_results_figs_v13_v2.py:plot_trajectory_comparison | figures/reference/fig3_trajectory_comparison.pdf; V13/final_fit/<cond>/<cond>_traj_5panel.png; V13/final_fit/<cond>/<cond>_<model>_trajectories.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | real panel cropped from pre-rendered 5-panel PNG |
| 3.5 | figure | 真实数据与四个模型的净位移分布 | code/figures/make_ch3_expansion_figs.py:fig_net_displacement | figures/reference/fig3_net_displacement.pdf; V13/PER_WORM_FEATURE_TABLE.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | per-worm net displacement |
| 3.6 | figure | 真实数据与四个模型的 CTX 分布 | code/figures/make_results_figs_v13_v2.py:plot_ctx_distribution(annotate_sig=True) | figures/reference/fig3_ctx_distribution_sig.pdf; V13/PER_WORM_FEATURE_TABLE.csv; V13/PAIRWISE_GROUP_STATS.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | Holm brackets from pairwise stats |
| 3.7 | figure | 四个模型的组间差异捕捉分数 | code/figures/make_results_figs_v13_v2.py:plot_feature_capture | figures/reference/fig3_feature_capture.pdf; V13/MODEL_GROUP_CAPTURE_SUMMARY.csv; V13/GROUP_DIFFERENCE_CAPTURE_BY_FEATURE.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | descriptive group-structure score |
| 3.8 | figure | 损失—组间差异捕捉分数二维图 | code/figures/make_results_figs_v13_v2.py:plot_loss_score_map | figures/reference/fig3_loss_score_map.pdf; V13/MODEL_GROUP_CAPTURE_SUMMARY.csv; V13/CV_ALL_FOLDS_results.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | model-level summary |
| 3.9 | figure | 真实数据与四个模型的 Cliff's delta 对照 | code/figures/make_ch3_expansion_figs.py:fig_cliffs_delta | figures/reference/fig3_cliffs_delta_标注.pdf; V13/PAIRWISE_GROUP_STATS.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | effect-size comparison |
| 3.10 | figure | 8 h 目标选择概率解析图 | code/figures/make_ch3_expansion_figs.py:fig_p_high_scan | figures/reference/fig3_p_high_scan.pdf; V13/ALL_CONDITIONS_results.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | analytic p_high scan |
| 3.11 | figure | 5 折参数集上的价值项消融 | code/validation/fold_ablation_analysis.py | figures/reference/fig_fold_ablation.pdf; V13/CV_FITTED_PARAMS.csv; VAL/fold_ablation_summary.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md); E:\ZHY\code\AssociativeModel\cal\experimental data\<1g-1h\|1g-4h\|1g-end\|5g-1h\|5g-4h\|5g-end>\**\*_second_clear.csv (+ *_rectangle_info.csv) | 5-fold parameters; 20 simulated worms/fold |
| 3.12 | figure | 价值项消融与耦合参数 | code/validation/value_state_link_analysis.py; code/figures/plot_value_state_figures.py | figures/reference/fig_value_state_ablation.pdf; V13/ALL_CONDITIONS_results.csv; VAL/value_state_summary.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | final-parameter counterfactual simulation |
| 3.13 | figure | 真实 HMM 与 KRW-switch 的 PR 统计 | code/validation/hmm_pr_analysis.py | figures/reference/fig_hmm_pr_model.pdf; VAL/hmm_pr_summary.csv; VAL/value_state_summary.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | real HMM + model PR statistics |
| 3.14 | figure | 状态条件 \|omega\|：真实 HMM vs KRW-switch | code/validation/state_conditional_kinematics.py; code/figures/replot_state_conditional.py | figures/reference/fig_state_conditional_agl.pdf; VAL/state_conditional_summary.csv; VAL/hmm_pr_summary.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md); Fitting/hmm_seq_cache; Fitting/xy_seq_cache | per-worm state means |
| 3.15 | figure | PR 进入概率对 CTX 与速度的回归 | code/validation/ctx_transition_test.py; code/figures/make_ctx_transition_materials.py | figures/reference/fig_ctx_transition.pdf; VAL/ctx_transition_entry.csv; VAL/hmm_pr_summary.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md); Fitting/regression_cache; Fitting/hmm_seq_cache | cluster-robust SE by worm |
| 3.1 | table | 真实数据与四个模型的平均离中线距离 | code/tables/make_thesis_tables.py:table3_1_spatial; code/core/AnalyzeFitResults_V13.py | tables/generated/table3_1_spatial.csv; V13/PER_WORM_FEATURE_TABLE.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | mean mean_dist_to_midline |
| 3.2 | table | 两个 switch 模型的最终拟合参数 | code/tables/make_thesis_tables.py:table3_2_final_params; code/core/DistributionOverlapDecision.py | tables/generated/table3_2_final_params.csv; V13/ALL_CONDITIONS_results.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | final fit |
| 3.3 | table | 贴近搜索边界的参数及解释限制 | code/tables/make_thesis_tables.py:table3_3_boundary | tables/generated/table3_3_boundary.csv; V13/ALL_CONDITIONS_results.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | selected boundary hits |
| 3.4 | table | PR 样状态时间占比：HMM 与模型消融 | code/tables/make_thesis_tables.py:table3_4_pr_ablation; code/validation/hmm_pr_analysis.py; code/validation/value_state_link_analysis.py | tables/generated/table3_4_pr_ablation.csv; VAL/hmm_pr_summary.csv; VAL/value_state_summary.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md) | real HMM + model ablations |
| 3.5 | table | 真实 HMM、KRW-switch、non-switch、KRW-AR1 的 PR 统计 | code/tables/make_thesis_tables.py:table3_5_model_direct; code/validation/temporal_control_analysis.py; code/validation/nonswitch_pr_validation.py; code/validation/ar1_fit_grid.py | tables/generated/table3_5_model_direct.csv; VAL/temporal_validation_summary.csv; VAL/nonswitch_validation_summary.csv; VAL/ar1_best_params.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md); Fitting/hmm_seq_cache; Fitting/xy_seq_cache | non-switch row generated by nonswitch_pr_validation.py |
| 3.6 | table | 高盐组 CTX 描述统计 | code/tables/make_thesis_tables.py:table3_6_high_salt; code/validation/high_salt_summary.py | tables/generated/table3_6_high_salt.csv; VAL/high_salt_ctx_summary.csv | condition_dict.pkl (~15 GB; not committed; schema in data/README.md); high-salt keys | descriptive only; not used in main fit |
| 3.7 | table | 三种训练条件的控制差异 | manual: tables/MANUAL_TABLES.md | none | none | experimental-design table |
| 3.8 | table | 本文能够支持与不能支持的表述 | manual: tables/MANUAL_TABLES.md | none | none | synthesis of results |
| 4.1 | figure | 线虫联合学习候选神经环路 | manual: figures/source/fig4_circuit_hypothesis.png; figures/source/thesis_figures_source.pptx | figures/reference/fig4_circuit_hypothesis.png | none | schematic; redrawn manually |
| 4.1 | table | 主要结论的证据与限制 | manual: tables/MANUAL_TABLES.md | none | none | synthesis of results |

## Path abbreviations

- `V13` = `results/v13`
- `VAL` = `results/validation`
- `PKL` = `condition_dict.pkl` (~15 GB, not committed)
- `manual` = schematic/conceptual item with no plotting/computation code

## Raw-data path

```text
E:\ZHY\code\AssociativeModel\cal\experimental data\<1g-1h|1g-4h|1g-end|5g-1h|5g-4h|5g-end>\**\*_second_clear.csv (+ *_rectangle_info.csv)
```

`SaveFeatures.py` converts these files to `condition_dict.pkl` (~15 GB), which is not committed.
The full repository only contains derived summary CSVs under `results/`.
