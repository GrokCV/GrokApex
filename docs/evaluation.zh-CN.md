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

## 如何判定命中、漏检与误检

Hard 在标注文件中记为 `weak`。评测脚本针对每个评测子集和每个距离阈值分别匹配。在单张图像内，依次处理置信度从高到低的预测点。

1. 在阈值范围内，优先匹配最近且尚未匹配的船体中心。距离恰好等于阈值也算命中。
2. 如果范围内的目标都已匹配，该预测记为重复误检。
3. 如果范围内没有目标，再检查预测点是否落在忽略区域。落在区域内的预测不计分，其余记为误检。
4. 最后仍没有匹配的目标记为漏检。

**AP** 在 101 个召回率水平上对插值精确率取平均。全局排序时，置信度相同的预测先按图像 ID 排序，再按预测 ID 的字符串顺序排序。

**R@8 和 R@16** 分别表示在 8 和 16 像素半径下，每张图平均误检数不超过 0.1 时可以达到的最高召回率。同一置信度的预测会在同一个阈值下一起计入。

完整指标见[论文表 1](../README.zh-CN.md)。
