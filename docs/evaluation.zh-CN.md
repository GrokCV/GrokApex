# WakeShip 船位评测指南

**简体中文** · [English](evaluation.md) · [返回首页](../README.zh-CN.md)

## 准备数据

请在仓库根目录运行命令。将统一编号的 WakeShip 图像和配套标注包解压到同一目录。配套包只含标注和清单，图像需单独准备。

```text
data/WakeShip/
├── images/
│   ├── satellite/
│   └── uav/
└── benchmark/
    ├── table1/
    │   ├── training/     # instances_train.json 和 instances_val.json
    │   ├── splits/       # val.txt 和 test.txt
    │   └── labels/       # 评测协议、目标和忽略区域
    └── mixed/
        └── instances_train.json
```

通用版 WakeShip 测试集有 3,619 张图像。论文表 1 固定使用其中 2,922 张图像，以及对应的目标与忽略区域。评测脚本会先校验协议文件、图像清单和标注文件的哈希值。

如果数据保存在其他位置，加上 `--data /path/to/WakeShip`。默认评测测试集，使用 `--split val` 可切换到验证集。

## 评测 ApexDet

```sh
python evaluate.py --weights weights/apexdet_wakeship_table1_ema.pth \
  --predictions output/apexdet.jsonl --output output/apexdet_metrics.json
```

导出时使用 768 × 768 单视图 RGB 图像、FP32 运算和 300 个查询。保留置信度不低于 0.0001 的预测，解码后不再进行非极大值抑制（NMS）。AQI 在解码前选择局部峰值。脚本关闭 cuDNN 和矩阵乘法的 TF32，并严格匹配权重中全部 810 个张量及缓冲区的键名。

## 评测 Oriented-DETR

### 导出旋转框预测

准备[对应版本的 Oriented-DETR](https://github.com/zhaozeyang108/Oriented-DETR/tree/ceed927be139dfc3d03e8380894cf683131e7f37)，编译可变形注意力算子，并确保 Python 可以导入该算子。参考导出环境为独立的 Python 3.8、PyTorch 1.12.1 和 CUDA 11.3。模型使用四尺度 ResNet-50 配置，类别数为 1，查询数为 900。

```sh
python tools/export_oriented_detr.py --repo /path/to/Oriented-DETR \
  --weights weights/oriented_detr_wakeship_table1_epoch45.pth \
  --predictions output/oriented_detr.jsonl
```

### 计算指标

切换回 ApexDet 环境，用同一个评测脚本计算分数。

```sh
python evaluate.py --obb --predictions output/oriented_detr.jsonl \
  --output output/oriented_detr_metrics.json
```

旋转框中心取四个顶点的坐标均值。评测脚本会检查预测点与该中心的距离是否在 0.25 像素以内。

## 如何判定命中、漏检与误检

Hard 在标注文件中记为 `weak`。评测脚本针对每个评测子集和每个距离阈值分别匹配。在单张图像内，依次处理置信度从高到低的预测点。

1. 在阈值范围内，优先匹配最近且尚未匹配的船体中心。距离恰好等于阈值也算命中。
2. 如果范围内的目标都已匹配，该预测记为重复误检。
3. 如果范围内没有目标，再检查预测点是否落在忽略区域。落在区域内的预测不计分，其余记为误检。
4. 最后仍没有匹配的目标记为漏检。

**AP** 在 101 个召回率水平上对插值精确率取平均。全局排序时，置信度相同的预测先按图像 ID 排序，再按预测 ID 的字符串顺序排序。

**R@8 和 R@16** 分别表示在 8 和 16 像素半径下，每张图平均误检数不超过 0.1 时可以达到的最高召回率。同一置信度的预测会在同一个阈值下一起计入。下表单位为百分数。

| 检测器 | Hard R@8 | Hard R@16 | Full R@8 | Full R@16 |
| --- | ---: | ---: | ---: | ---: |
| ApexDet | 90.37 | 94.14 | 91.24 | 95.04 |
| Oriented-DETR | 86.04 | 89.17 | 90.84 | 94.09 |

## 评测其他检测器

预测文件采用 JSONL 格式，每张图像占一行。没有检测结果的图像也要保留该行，将 `predictions` 设为空列表。请沿用 `labels/gt_full_test.jsonl` 中的图像 ID、文件名、宽度和高度。坐标使用原图像素，每张图最多提交 1,000 个预测，同一图像内的预测 ID 必须唯一。

```json
{"image_id":8,"file_name":"satellite/wakeship_000009.jpg","width":768,"height":768,"predictions":[{"prediction_id":0,"category_id":0,"score":0.91,"point_xy":[112.3,405.1]}]}
```

若评测旋转框，需为每个预测添加 `obb_polygon_xy` 字段，按四个顶点的顺序将八个坐标值放在一个列表中，并加上 `--obb` 参数。已有点预测时，运行 `python evaluate.py --predictions output/custom.jsonl` 即可。只计算分数时，安装 NumPy 并准备好配套标注就可以了。

## SHA-256 文件校验值

```text
89d882fe4a1e113dca867c4237313ee60b39dd4bc0111ed62ac017d5fc450ba6  apexdet_wakeship_table1_ema.pth
d0ac947c7b1600da15fec66e47af1ee3dad1f843f15c0189b9ff3032c716bb36  oriented_detr_wakeship_table1_epoch45.pth
40ada12656d576638b3ea6aa77a45cede1a24a5d8c12a1362908c229dfa43168  wakeship-benchmark.tar.gz
```
