# 人工智能课程实验（AI01–AI04）

《人工智能》课程四个实验的代码与结果汇总仓库。四个实验分别对应网络异常检测、集群负载预测与调度、网络人名消歧、小样本文本分类，全部用 Python 实现。

> 仓库只保留**源代码 + 结果表格 + 图表**，数据集、虚拟环境、训练好的模型文件均未上传（体积原因），按下方「数据准备」自行下载放置即可复现。

## 目录结构

```
.
├── AI01/   网络异常检测（清洗 → 划分 → 特征选择 → 多模型评估 → 鲁棒性）
├── AI02/   基于负载预测的动态资源调度（阿里 GPU 集群 trace）
├── AI03/   网络人名消歧（WePS-1 聚类消歧 + 官方指标评测）
├── AI04/   AGNews few-shot 文本分类（5/10/20-shot）
└── README.md
```

## 实验一 AI01：网络异常检测

- 代码：`AI01/network_event_experiment_template.py`
- 流程：数据质量检查与清洗 → 训练集 2/3、测试集 1/3 划分 → 参数提取与特征选择 → ANN / 朴素贝叶斯 / 决策树等模型训练 → 准确率、混淆矩阵、ROC-AUC 评估 → 10 折 × 10 轮鲁棒性实验
- 结果：`AI01/实验一输出/`（`00_报告汇总` 为汇总文本，`01`–`06` 为各阶段表格与图；`02` 中仅保留 `label_mapping.csv`，划分出的大 CSV 与 `07_模型与编码器` 下的模型文件未上传）
- 数据：课程群提供的 `第一个实验数据event.csv`，放在 `AI01/` 目录下（脚本中 `CSV_PATH` 可按需修改）

```bash
python AI01/network_event_experiment_template.py
```

## 实验二 AI02：基于负载预测的动态资源调度

- 代码：`AI02/src/`
- 流程：`01_explore_tables` 探查表结构 → `02_build_task_load` 构建任务/负载序列 → `03_train_demand_predict` 训练资源需求预测模型 → `04_scheduler_sim_task` 调度模拟对比
- 一键运行：`python AI02/src/run_all.py`
- 结果：`AI02/reports/figures/`（预测曲线等）、`AI02/reports/tables/`
- 数据：[alibaba/clusterdata — cluster-trace-gpu-v2020](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020)，解压后修改 `AI02/src/config.py` 中的 `DATA_DIR`，中间产物会生成到 `AI02/data/processed/`

```bash
pip install -r AI02/requirements.txt
python AI02/src/run_all.py
```

## 实验三 AI03：网络人名消歧

- 代码：`AI03/scripts/`（`00`–`11` 按编号顺序执行，`common.py` 为公共配置与工具）
- 流程：数据检查 → 语料构建 → 数据探索 → 聚类基线 → TF-IDF / TF-IDF+SVD / 字符级 TF-IDF 凝聚层次聚类 → 指标评估 → 调用会议官方 scorer → 报告图表与文档生成
- 结果：`AI03/reports/figures/`、`reports/tables/`、`reports/systems/`（各系统评测输出）、`reports/official_eval/`
- 数据：[WePS-1](http://nlp.uned.es/weps/)（附带 WePS-2），按脚本约定放到 `AI03/data/raw/weps/weps-1/`

```bash
pip install -r AI03/requirements.txt
python AI03/scripts/01_build_corpus.py     # 后续按 02→11 顺序执行
```

## 实验四 AI04：AGNews few-shot 文本分类

- 代码：`AI04/scripts/task4_fewshot_agnews.py`
- 流程：在 AGNews 上做 5-shot / 10-shot / 20-shot 分类，对比 TF-IDF + LogisticRegression 与 SBERT（all-mpnet-base-v2）+ LogisticRegression
- 结果：`AI04/results/`（各 shot 的准确率、混淆矩阵、汇总 CSV 与 metadata）、`AI04/report_assets/`（对比图）
- 数据：[AGNews 下载](https://cloud.tsinghua.edu.cn/f/0fb6af2a1e6647b79098/?dl=1)，解压为 `AI04/ag_news/`（含 `train.csv`、`test.csv`、`classes.txt`）；句向量模型放在 `AI04/all-mpnet-base-v2-main/`，或让脚本从 HuggingFace 在线拉取

```bash
pip install -r AI04/requirements-task4.txt
python AI04/scripts/task4_fewshot_agnews.py
```

## 环境

- Python 3.10+
- 依赖见各项目下的 `requirements.txt`（AI01 使用 scikit-learn / pandas / matplotlib）
- 各项目独立建虚拟环境，`.venv/` 已在 `.gitignore` 中排除

## 说明

本项目为课程实验作业，部分基线代码参考开源实现，实验设计、调试、结果分析与报告由本人完成。
