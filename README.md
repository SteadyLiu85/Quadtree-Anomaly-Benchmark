# Quadtree Anomaly Benchmark

## 目录

```text
quadtree_ad/
├─ .gitignore
├─ README.md
├─ pyproject.toml
├─ configs/
│  ├─ manifest.yaml
│  └─ mvtec.yaml
├─ scripts/
│  ├─ run_fit.py
│  ├─ run_eval.py
│  ├─ run_infer.py
│  ├─ inspect.py
│  ├─ visualize.py
│  ├─ sweep.py
│  └─ smoke.py
├─ src/
│  └─ quadtree_ad/
│     ├─ api.py
│     ├─ metrics.py
│     ├─ cli/
│     ├─ config/
│     ├─ data/
│     ├─ features/
│     ├─ hierarchy/
│     ├─ memory/
│     ├─ pipeline/
│     ├─ sampling/
│     ├─ scoring/
│     └─ utils/
└─ tests/
   └─ smoke_test.py
```

## Pipeline

### 1. Problem Statement

目标是：

- 仅用正常样本训练
- 测试时输出图像级异常分数
- 同时输出与输入分辨率一致的像素级异常热力图

对应代码：

- `src/quadtree_ad/api.py`
- `src/quadtree_ad/metrics.py`
- `src/quadtree_ad/config/schema.py`

### 2. 高分辨率特征提取与多层四叉树构建

方案里的这一部分包含：

- 保持较高输入分辨率
- 提取多层 CNN 中间特征
- 将多层特征组织成四叉树式层级结构
- 在高层特征图仍然过大时补充 root layer

对应代码：

- `src/quadtree_ad/features/backbone.py`
- `src/quadtree_ad/features/pyramid.py`
- `src/quadtree_ad/hierarchy/topology.py`

### 3. 密度感知的集成局部敏感哈希采样

方案里的这一部分包含：

- 在训练阶段收集正常特征
- 避免传统 coreset 的高复杂度
- 使用 DA-LSH 做密度感知采样
- 构建分层 memory bank

对应代码：

- `src/quadtree_ad/sampling/base.py`
- `src/quadtree_ad/sampling/density_aware_lsh.py`
- `src/quadtree_ad/memory/bank.py`
- `src/quadtree_ad/pipeline/trainer.py`

### 4. 基于软门控机制的异常检测

方案里的这一部分包含：

- 分层 KNN 距离异常打分
- 各层独立归一化
- 高层向低层做 soft gate 上下文调制
- 将叶子层异常分数上采样为最终热力图

对应代码：

- `src/quadtree_ad/scoring/statistics.py`
- `src/quadtree_ad/scoring/fusion.py`
- `src/quadtree_ad/pipeline/predictor.py`

### 5.基于树剪枝的高效预测

方案里的这一部分包含：

- 做 ROC 指标时走全像素打分链路
- 做部署推理时可以启用树剪枝
- 高层低异常区域可提前停止继续分裂

对应代码：

- 阈值统计：`src/quadtree_ad/scoring/statistics.py`
- 剪枝开关：`src/quadtree_ad/api.py`
- 自顶向下选择性计算：`src/quadtree_ad/pipeline/predictor.py`

## 功能

### `configs/`

- `manifest.yaml`：CSV 清单型数据集的模板配置。
- `mvtec.yaml`：MVTec 风格目录数据集的模板配置。

### `scripts/`

- `run_fit.py`：训练入口。
- `run_eval.py`：评估入口，生成指标和可选热力图。
- `run_infer.py`：单图或图片目录推理入口。
- `inspect.py`：检查数据索引、类别、split 和标签统计。
- `visualize.py`：生成预测热图、GT 对比图和样本面板。
- `sweep.py`：按类别批量生成配置并顺序运行训练/评估。
- `smoke.py`：运行最小合成数据冒烟测试。

### `config/`

配置 schema、默认参数和 YAML 加载入口。

### `data/`

通用数据层。训练和评估流程不直接绑定某一个数据集目录，而是先统一构建索引。

当前支持：

- `mvtec_dir`
- `manifest_csv`
- `image_folder`

### `features/`

主干网络特征提取与多层特征金字塔封装。

### `hierarchy/`

四叉树层级的拓扑定义，以及 top-down / bottom-up 顺序。

### `sampling/`

采样接口与 DA-LSH 实现。

### `memory/`

分层 memory bank 存储与 KNN 查询。

### `scoring/`

层内归一化、分裂阈值估计、软门控融合。

### `pipeline/`

训练期 memory bank 构建，以及推理期异常预测。

### `cli/`

真正的命令行逻辑实现。

### `utils/`

YAML/JSON 读写、设备选择、图像转换、overlay、上采样等通用工具。

## 配置

两个模板配置：

- `configs/manifest.yaml`
- `configs/mvtec.yaml`

## 运行

### 1. 检查数据索引

```powershell
python scripts/inspect.py --config configs/your_local_config.yaml
```

### 2. 训练

```powershell
python scripts/run_fit.py --config configs/your_local_config.yaml
```

### 3. 评估

```powershell
python scripts/run_eval.py --config configs/your_local_config.yaml --checkpoint outputs/your_run/model.pt --save-vis
```

### 4. 可视化

```powershell
python scripts/visualize.py --config configs/your_local_config.yaml --checkpoint outputs/your_run/model.pt --max-images 24
```

### 5. 推理

```powershell
python scripts/run_infer.py --config configs/your_local_config.yaml --checkpoint outputs/your_run/model.pt --input path/to/image_or_folder
```

## 评估输出

核心指标写入 `eval_metrics.json`。

当前主指标：

- `instance_auroc`
- `image_auroc`
- `image_ap`
- `full_pixel_auroc`
- `full_pixel_ap`
- `anomaly_pixel_auroc`
- `anomaly_pixel_ap`
