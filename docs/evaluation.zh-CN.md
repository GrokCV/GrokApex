# WakeShip 船位评测指南

[English](evaluation.md) · **简体中文** · [返回首页](../README.zh-CN.md)

## 准备数据

按首页说明下载并解压 `WakeShip.zip`。Google Drive 版本使用通用数据集划分，测试集共有 3,619 张图。[WakeShip 数据下载](../README.zh-CN.md)

表 1 的评测目标和忽略区域随仓库提供。下载好图像和对应模型权重后，即可运行下方命令。脚本会先校验计分文件。

默认数据根目录为 `data/WakeShip/`，也可用 `--data /path/to/WakeShip` 指定。用 `--split val` 可切换至该协议的验证集。

## 评测 ApexDet

```sh
python evaluate.py --weights weights/apexdet_wakeship_table1_ema.pth \
  --predictions output/apexdet.jsonl --output output/apexdet_metrics.json
```

导出时使用 768 × 768 单视图 RGB 图像、FP32 运算和 300 个查询。保留置信度不低于 0.0001 的预测，解码后不再进行非极大值抑制（NMS）。AQI 在解码前选择局部峰值。脚本关闭 cuDNN 和矩阵乘法的 TF32，并严格匹配权重中全部 810 个张量及缓冲区的键名。

输出的 JSON 在 Hard 和 Full 下分别列出 AP@8、AP@12 和 AP@16。AP@12 对应 `metrics_percent.Hard["12"].ap` 和 `metrics_percent.Full["12"].ap`。

## 如何判定命中、漏检与误检

Hard 在标注文件中记为 `weak`。评测脚本针对每个评测子集和每个距离阈值分别匹配。在单张图像内，依次处理置信度从高到低的预测点。

1. 在阈值范围内，优先匹配最近且尚未匹配的船体中心。距离恰好等于阈值也算命中。
2. 如果范围内的目标都已匹配，该预测记为重复误检。
3. 如果范围内没有目标，再检查预测点是否落在忽略区域。落在区域内的预测不计分，其余记为误检。
4. 最后仍没有匹配的目标记为漏检。

**AP** 在 101 个召回率水平上对插值精确率取平均。全局排序时，置信度相同的预测先按图像 ID 排序，再按预测 ID 的字符串顺序排序。

**R@8 和 R@16** 分别表示在 8 和 16 像素半径下，每张图平均误检数不超过 0.1 时可以达到的最高召回率。同一置信度的预测会在同一个阈值下一起计入。

WakeNet 在论文表 1 中以尾迹顶点计分。评测已有 WakeNet 点预测时，使用 `python evaluate.py --protocol wakenet --predictions output/wakenet.jsonl`。

完整指标见[论文表 1](../README.zh-CN.md)。
