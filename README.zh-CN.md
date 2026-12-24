# GrokApex

**简体中文** · [English](README.md)

**超越可见船体：面向船舶检测的统一顶点–射线表示**

*Beyond the Visible Hull: A Unified Apex–Ray Representation for Ship Detection*

船体轮廓看不清时，水面上的两条尾迹仍能提示船在哪里。ApexDet 用一个顶点表示船位，用从该点出发的两条有向射线表示尾迹。只有船体标注的样本也能参与训练，为模型提供类别和位置监督。

[模型权重](https://github.com/GrokCV/GrokApex/releases) · [评测指南](docs/evaluation.zh-CN.md) · [训练与混合监督](docs/training.zh-CN.md) · [模型源码](apexdet/models/apex_ray/model.py)

[![ApexDet 整体框架，包含顶点锚定的查询初始化和射线条件几何注意力](assets/apexdet-overview.png)](assets/apexdet-overview.png)

*论文图 3。AQI 从特征图中找出候选船位并初始化两条射线。解码器通过 RCGA 在船位附近和射线沿途采样，逐层修正船位与方向。*

## WakeShip 测试结果

下表使用论文表 1 的 2,922 张测试图像，采用单视图推理。AP 以百分数表示，@8、@12 和 @16 分别允许 8、12 和 16 个原图像素的定位误差。

| 检测器 | 骨干网络 | 参数量 | Hard AP@8 | Hard AP@12 | Hard AP@16 | Full AP@8 | Full AP@12 | Full AP@16 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ApexDet** | HGNetv2-B0 | **13.26 M** | **88.64** | **92.18** | **93.78** | **91.16** | **94.67** | **95.79** |
| Oriented-DETR | ResNet-50 | 57.06 M | 80.02 | 82.75 | 84.33 | 91.13 | 93.58 | 94.85 |

**Hard** 统计 1,246 个船体轮廓难以辨认的目标。**Full** 统计全部 3,047 个与尾迹配对的目标，其中包含 Hard。两组评测使用同一批图像。[评测指南](docs/evaluation.zh-CN.md) 介绍了匹配规则、每张图平均误检不超过 0.1 个时的召回率，以及 Oriented-DETR 的复现方法。

## 检测结果可视化

以下四组场景摘自论文图 6。第一列的黄色方框标出右侧三列的放大区域。绿色框表示 Oriented-DETR 的预测，绿色点和射线表示 ApexDet 的预测，红色虚线圈标出漏检。点击任一图片可查看大图。

| 原图与放大区域 | 人工标注 | Oriented-DETR | ApexDet |
| :---: | :---: | :---: | :---: |
| [![相邻船只 · 原图与放大区域](assets/wakeship/scene-1.png)](assets/wakeship/scene-1.png) | [![相邻船只 · 人工标注](assets/wakeship/annotation-1.png)](assets/wakeship/annotation-1.png) | [![相邻船只 · Oriented-DETR](assets/wakeship/oriented-detr-1.png)](assets/wakeship/oriented-detr-1.png) | [![相邻船只 · ApexDet](assets/wakeship/apexdet-1.png)](assets/wakeship/apexdet-1.png) |
| [![白色浪花 · 原图与放大区域](assets/wakeship/scene-2.png)](assets/wakeship/scene-2.png) | [![白色浪花 · 人工标注](assets/wakeship/annotation-2.png)](assets/wakeship/annotation-2.png) | [![白色浪花 · Oriented-DETR](assets/wakeship/oriented-detr-2.png)](assets/wakeship/oriented-detr-2.png) | [![白色浪花 · ApexDet](assets/wakeship/apexdet-2.png)](assets/wakeship/apexdet-2.png) |
| [![弧形尾迹 · 原图与放大区域](assets/wakeship/scene-3.png)](assets/wakeship/scene-3.png) | [![弧形尾迹 · 人工标注](assets/wakeship/annotation-3.png)](assets/wakeship/annotation-3.png) | [![弧形尾迹 · Oriented-DETR](assets/wakeship/oriented-detr-3.png)](assets/wakeship/oriented-detr-3.png) | [![弧形尾迹 · ApexDet](assets/wakeship/apexdet-3.png)](assets/wakeship/apexdet-3.png) |
| [![微弱尾迹 · 原图与放大区域](assets/wakeship/scene-4.png)](assets/wakeship/scene-4.png) | [![微弱尾迹 · 人工标注](assets/wakeship/annotation-4.png)](assets/wakeship/annotation-4.png) | [![微弱尾迹 · Oriented-DETR](assets/wakeship/oriented-detr-4.png)](assets/wakeship/oriented-detr-4.png) | [![微弱尾迹 · ApexDet](assets/wakeship/apexdet-4.png)](assets/wakeship/apexdet-4.png) |

## 单张图片推理

建议使用 Python 3.11、PyTorch 2.5.1 和 torchvision 0.20.1。将 ApexDet 权重放入 `weights/`，在仓库根目录运行以下命令。

```sh
python -m pip install -r requirements.txt
python predict.py example.jpg --weights weights/apexdet_wakeship_table1_ema.pth
```

使用 CPU 推理时，加上 `--device cpu`。输出的三个数组按索引一一对应。

- `scores` 给出每个检测结果的置信度。
- `apex` 给出船位在原图中的像素坐标 `[x, y]`。
- `rays` 给出缩放后图像上的两个单位方向向量。两条射线没有固定顺序，但每条都有方向。若原图不是正方形，将向量的横、纵分量分别乘以原图宽度和高度，再归一化，即可在原图中绘制。

## 复现论文表 1

将 WakeShip 图像解压到 `data/WakeShip/`，再将单独的 `wakeship-benchmark.tar.gz` 解压到同一目录。这个[配套标注包](docs/evaluation.zh-CN.md)包含论文使用的图像清单、训练标注和评测忽略区域。通用版 WakeShip 测试集还包含其他图像，复现表 1 时请使用配套清单。

```sh
tar -xzf wakeship-benchmark.tar.gz -C data/WakeShip
python evaluate.py --weights weights/apexdet_wakeship_table1_ema.pth \
  --predictions output/apexdet.jsonl --output output/apexdet_metrics.json
```

这条命令会先导出预测，再评测 Hard 和 Full。请使用新的输出文件名。如已有预测，去掉 `--weights`，通过 `--predictions` 指定现有 JSONL 文件即可。

## 训练与混合监督

| 配置 | 训练监督 | 输入分辨率 |
| --- | --- | --- |
| [论文表 1 的 ApexDet](configs/apexdet_wakeship.yml) | 与尾迹配对的船位和射线 | 768 × 768 |
| [混合监督](configs/apexdet_mixed.yml) | 所有符合条件的船体都监督位置，有射线标注时再监督方向 | 768 × 768 |
| [混合监督，640](configs/apexdet_mixed_640.yml) | 沿用相同的混合监督标注 | 640 × 640 |

只有船体标注时，设置 `ray_valid: false`。匈牙利匹配、各层解码器损失和稠密候选分支的损失都会跳过该目标的射线项，同时保留分类和位置监督。

[训练指南](docs/training.zh-CN.md)介绍了训练命令、标注格式和权重选择方法。两份参考权重均对应论文表 1。混合监督提供训练配置，640 版本与论文表 7 原始实验的一致性尚未核实。

## 论文与代码对照

| 论文模块 | 代码实现 |
| --- | --- |
| ApexDet | [模型](apexdet/models/apex_ray/model.py) · [解码器](apexdet/models/apex_ray/decoder.py) |
| 射线条件几何注意力（RCGA） | [采样与注意力](apexdet/models/apex_ray/rcga.py) · [多尺度特征聚合](apexdet/models/dfine/dfine_decoder.py) |
| 顶点锚定的查询初始化（AQI） | [稠密候选与查询初始化](apexdet/models/apex_ray/query_initialization.py) |
| 顶点–射线几何表示 | [位置编码](apexdet/models/apex_ray/position_embedding.py) · [射线距离](apexdet/models/geometry/geometry.py) |
| 整体实例匹配与优化 | [匹配器](apexdet/models/geometry/matcher.py) · [损失函数](apexdet/models/apex_ray/criterion.py) · [监督掩码](apexdet/models/geometry/supervision.py) |

## 权重与致谢

| 权重文件 | 选择依据 |
| --- | --- |
| `apexdet_wakeship_table1_ema.pth` | 第 106 轮 EMA，验证集顶点与射线联合 AP 最高 |
| `oriented_detr_wakeship_table1_epoch45.pth` | 第 45 轮，四尺度基线，900 个查询 |

加载前请核对[文件校验值](docs/evaluation.zh-CN.md)。本项目基于 D-FINE 和 RT-DETR 开发，源码和[许可证](LICENSE)保留了上游声明。基线预测导出脚本使用 [Oriented-DETR](https://github.com/zhaozeyang108/Oriented-DETR) 的实现。
