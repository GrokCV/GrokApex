# GrokApex

**简体中文** · [English](README.md)

**超越可见船体：面向船舶检测的统一顶点–射线表示**

*Beyond the Visible Hull: A Unified Apex–Ray Representation for Ship Detection*

船体轮廓看不清时，水面上的两条尾迹仍能提示船在哪里。ApexDet 用一个顶点表示船位，用从该点出发的两条有向射线表示尾迹。只有船体标注的样本也能参与训练，为模型提供类别和位置监督。

[模型权重](https://github.com/GrokCV/GrokApex/releases) · [评测指南](docs/evaluation.zh-CN.md) · [训练与混合监督](docs/training.zh-CN.md) · [模型源码](apexdet/models/apex_ray/model.py)

[![ApexDet 整体框架，包含顶点锚定的查询初始化和射线条件几何注意力](assets/apexdet-overview.png)](assets/apexdet-overview.png)

*论文图 3。AQI 从特征图中找出候选船位并初始化两条射线。解码器通过 RCGA 在船位附近和射线沿途采样，逐层修正船位与方向。*

## WakeShip 数据集

从 Google Drive 下载 `WakeShip.zip`，解压到仓库的 `data/` 目录。解压后，图像位于 `data/WakeShip/images/`，JSONL 标注位于 `data/WakeShip/annotations/`，划分清单位于 `data/WakeShip/splits/`。压缩包内的 `ANNOTATION_FORMAT.md` 说明了船体旋转框、尾迹射线及配对字段。

[下载 WakeShip.zip（6.58 GiB）](https://drive.google.com/file/d/17h8HjNNRtPRUuUfS5JqXRAcg8_jH-xc5/view?usp=drive_link)

### 论文使用的图片索引

每行是一个相对于 `data/WakeShip/images/` 的文件名，顺序与原实验一致。在仓库根目录运行下面的代码，可直接得到表 1 的测试图片路径。

| 划分 | 图片数 |
| --- | ---: |
| [表 1 训练集](data/splits/table1_train.txt) | 8,764 |
| [表 1 验证集](data/splits/table1_val.txt) | 2,922 |
| [表 1 测试集](data/splits/table1_test.txt) | 2,922 |
| [混合监督训练集](data/splits/mixed_train.txt) | 8,748 |

```python
from pathlib import Path

image_root = Path("data/WakeShip/images")
index = Path("data/splits/table1_test.txt")
image_paths = [image_root / name for name in index.read_text(encoding="utf-8").splitlines()]
```

按索引读取图片即可运行推理。计算表 1 分数还需要实验归档中的评测目标和忽略区域，详见[评测指南](docs/evaluation.zh-CN.md)。

## WakeShip 测试结果

论文表 1 汇总了 32 种方法在 2,922 张测试图像上的船位检测结果。Hard 关注船体轮廓难以辨认的目标，Full 包含 Hard。AP 和召回率均以百分数表示。@8、@12 和 @16 表示原图上的像素距离阈值。R@8 和 R@16 使用每张图平均误检数不超过 0.1 的限制。

[下载完整表格与权重索引](docs/table1.csv) · [模型权重](https://github.com/GrokCV/GrokApex/releases)

<table>
<thead>
<tr><th rowspan="2">方法</th><th rowspan="2">发表来源</th><th rowspan="2">骨干网络</th><th colspan="5">Hard</th><th colspan="5">Full</th><th rowspan="2">参数量 (M)</th><th rowspan="2">FPS</th></tr>
<tr><th>AP@8</th><th>AP@12</th><th>AP@16</th><th>R@8</th><th>R@16</th><th>AP@8</th><th>AP@12</th><th>AP@16</th><th>R@8</th><th>R@16</th></tr>
</thead>
<tbody>
<tr><th colspan="15" align="left">船体框检测器</th></tr>
<tr><td>DRENet</td><td>TGRS’22</td><td>YOLOv5s</td><td>23.44</td><td>24.58</td><td>24.70</td><td>2.73</td><td>2.89</td><td>52.86</td><td>55.72</td><td>56.99</td><td>20.64</td><td>21.66</td><td>5.98</td><td>80.2</td></tr>
<tr><td>ORFENet</td><td>TGRS’24</td><td>ResNet-50</td><td>32.82</td><td>34.65</td><td>35.53</td><td>10.75</td><td>11.72</td><td>61.66</td><td>65.98</td><td>67.59</td><td>25.21</td><td>31.47</td><td>33.99</td><td>20.4</td></tr>
<tr><td>LTDNet</td><td>TGRS’25</td><td>RepViT</td><td>33.38</td><td>35.34</td><td>36.49</td><td>14.04</td><td>15.17</td><td>71.79</td><td>75.04</td><td>76.61</td><td>39.28</td><td>43.12</td><td><strong>4.78</strong></td><td>71.7</td></tr>
<tr><td>Oriented RepPoints</td><td>CVPR’22</td><td>ResNet-50</td><td>75.31</td><td>78.79</td><td>79.95</td><td>78.33</td><td>83.07</td><td>88.09</td><td>91.09</td><td>92.03</td><td>82.97</td><td>88.71</td><td>36.60</td><td>17.2</td></tr>
<tr><td>Rotated RetinaNet</td><td>ICCV’17</td><td>ResNet-50</td><td>58.85</td><td>62.39</td><td>64.19</td><td>50.08</td><td>57.78</td><td>77.59</td><td>81.78</td><td>83.92</td><td>57.20</td><td>67.64</td><td>36.13</td><td>16.5</td></tr>
<tr><td>S2A-Net</td><td>TGRS’22</td><td>ResNet-50</td><td>47.03</td><td>49.31</td><td>49.99</td><td>23.03</td><td>25.68</td><td>75.67</td><td>80.66</td><td>82.58</td><td>43.94</td><td>52.08</td><td>38.54</td><td>25.4</td></tr>
<tr><td>BBAVectors</td><td>WACV’21</td><td>ResNet-101</td><td>52.36</td><td>55.50</td><td>56.71</td><td>36.36</td><td>40.93</td><td>80.16</td><td>82.55</td><td>83.63</td><td>56.61</td><td>60.49</td><td>72.42</td><td>26.7</td></tr>
<tr><td>YOLOv8m-OBB</td><td>Ultralytics</td><td>Native-m</td><td>58.38</td><td>60.76</td><td>61.51</td><td>57.87</td><td>60.35</td><td>70.14</td><td>72.82</td><td>73.57</td><td>62.16</td><td>65.34</td><td>26.42</td><td>87.4</td></tr>
<tr><td>MessDet (Strict)</td><td>ICCV’25</td><td>RECSPNeXt</td><td>72.99</td><td>76.25</td><td>77.61</td><td>77.05</td><td>81.62</td><td>89.64</td><td>92.37</td><td>93.15</td><td>85.10</td><td>89.89</td><td>15.09</td><td>5.2</td></tr>
<tr><td>Rotated RTMDet</td><td>arXiv’22</td><td>CSPNeXt-m</td><td>53.40</td><td>56.76</td><td>57.87</td><td>48.48</td><td>54.25</td><td>76.88</td><td>82.57</td><td>84.24</td><td>58.06</td><td>71.28</td><td>24.66</td><td>32.1</td></tr>
<tr><td>YOLO12-OBB</td><td>NeurIPS’25</td><td>Native-m</td><td>41.91</td><td>44.06</td><td>44.65</td><td>12.68</td><td>13.32</td><td>76.59</td><td>79.06</td><td>79.97</td><td>43.19</td><td>45.45</td><td>20.99</td><td>66.5</td></tr>
<tr><td>YOLO26-OBB</td><td>Ultralytics</td><td>Native-m</td><td>48.87</td><td>50.30</td><td>51.10</td><td>49.84</td><td>52.09</td><td>66.84</td><td>68.83</td><td>69.74</td><td>56.48</td><td>58.78</td><td>23.47</td><td><strong>91.8</strong></td></tr>
<tr><td>Rotated ATSS</td><td>CVPR’20</td><td>ResNet-50</td><td>51.52</td><td>54.59</td><td>55.40</td><td>41.97</td><td>46.15</td><td>77.67</td><td>81.71</td><td>82.91</td><td>58.09</td><td>65.18</td><td>36.01</td><td>28.6</td></tr>
<tr><td>R3Det</td><td>AAAI’21</td><td>ResNet-50</td><td>48.04</td><td>50.86</td><td>52.16</td><td>27.45</td><td>31.22</td><td>74.55</td><td>80.07</td><td>82.50</td><td>44.04</td><td>55.50</td><td>41.58</td><td>22.9</td></tr>
<tr><td>CFA RepPoints</td><td>CVPR’21</td><td>ResNet-50</td><td>71.91</td><td>74.80</td><td>76.08</td><td>70.87</td><td>75.76</td><td>86.56</td><td>89.44</td><td>90.61</td><td>78.37</td><td>84.08</td><td>36.60</td><td>25.0</td></tr>
<tr><td>Rotated FCOS</td><td>ICCV’19</td><td>ResNet-50</td><td>45.26</td><td>48.77</td><td>49.54</td><td>34.11</td><td>36.04</td><td>71.72</td><td>78.71</td><td>80.79</td><td>49.49</td><td>58.52</td><td>31.89</td><td>29.1</td></tr>
<tr><td>RetinaNet-GWD</td><td>ICML’21</td><td>ResNet-50</td><td>63.24</td><td>67.58</td><td>68.88</td><td>54.57</td><td>59.95</td><td>75.43</td><td>81.26</td><td>83.55</td><td>52.18</td><td>63.44</td><td>36.13</td><td>15.7</td></tr>
<tr><td>RetinaNet-KFIoU</td><td>ICLR’23</td><td>ResNet-50</td><td>55.27</td><td>59.74</td><td>60.75</td><td>41.89</td><td>48.48</td><td>78.78</td><td>82.70</td><td>83.95</td><td>54.41</td><td>63.18</td><td>36.13</td><td>17.2</td></tr>
<tr><td>Oriented R-CNN</td><td>ICCV’21</td><td>ResNet-50</td><td>47.43</td><td>49.44</td><td>50.00</td><td>15.41</td><td>16.61</td><td>79.03</td><td>81.64</td><td>82.62</td><td>44.90</td><td>48.57</td><td>41.13</td><td>36.9</td></tr>
<tr><td>Oriented R-CNN</td><td>ICCV’23</td><td>LSKNet-S</td><td>49.77</td><td>52.10</td><td>53.23</td><td>18.46</td><td>20.30</td><td>80.81</td><td>83.03</td><td>83.84</td><td>47.03</td><td>51.46</td><td>30.96</td><td>33.8</td></tr>
<tr><td>Oriented R-CNN</td><td>ECCV’26</td><td>PKINet-v2-S</td><td>47.35</td><td>49.98</td><td>50.98</td><td>17.26</td><td>19.18</td><td>78.92</td><td>81.41</td><td>82.43</td><td>44.90</td><td>48.21</td><td>30.71</td><td>32.1</td></tr>
<tr><td>Strip R-CNN</td><td>AAAI’26</td><td>StripNet-S</td><td>48.21</td><td>50.26</td><td>51.12</td><td>21.99</td><td>22.95</td><td>81.36</td><td>83.50</td><td>84.10</td><td>49.59</td><td>52.94</td><td>45.12</td><td>25.0</td></tr>
<tr><td>RoI Transformer</td><td>CVPR’19</td><td>ResNet-50</td><td>44.28</td><td>46.31</td><td>47.03</td><td>14.37</td><td>15.89</td><td>79.38</td><td>81.30</td><td>82.19</td><td>45.59</td><td>48.24</td><td>55.03</td><td>32.1</td></tr>
<tr><td>ReDet</td><td>CVPR’21</td><td>ReR50-C8</td><td>42.87</td><td>44.95</td><td>45.42</td><td>11.56</td><td>12.44</td><td>77.09</td><td>80.05</td><td>80.74</td><td>40.73</td><td>44.17</td><td>31.57</td><td>23.3</td></tr>
<tr><td>Gliding Vertex</td><td>TPAMI’21</td><td>ResNet-50</td><td>45.41</td><td>47.43</td><td>48.10</td><td>9.87</td><td>10.91</td><td>77.63</td><td>80.31</td><td>81.27</td><td>40.89</td><td>43.32</td><td>41.13</td><td>39.2</td></tr>
<tr><td>ARS-DETR</td><td>TGRS’24</td><td>ResNet-50</td><td>60.53</td><td>62.70</td><td>63.49</td><td>55.14</td><td>58.75</td><td>83.87</td><td>85.99</td><td>86.72</td><td>72.14</td><td>75.98</td><td>41.80</td><td>23.0</td></tr>
<tr><td>OrientedFormer</td><td>TGRS’24</td><td>ResNet-50</td><td>59.23</td><td>61.58</td><td>62.67</td><td>43.74</td><td>46.31</td><td>84.36</td><td>86.72</td><td>87.55</td><td>65.70</td><td>69.84</td><td>44.74</td><td>17.4</td></tr>
<tr><td>RHINO</td><td>WACV’25</td><td>ResNet-50</td><td>78.92</td><td>83.17</td><td>84.78</td><td>78.01</td><td>81.70</td><td>89.20</td><td>92.25</td><td>93.29</td><td>84.48</td><td>88.22</td><td>47.54</td><td>22.4</td></tr>
<tr><td>Oriented-DETR</td><td>ECCV’24</td><td>ResNet-50</td><td>80.02</td><td>82.75</td><td>84.33</td><td>86.04</td><td>89.17</td><td>91.13</td><td>93.58</td><td>94.85</td><td>90.84</td><td>94.09</td><td>57.06</td><td>13.0</td></tr>
<tr><th colspan="15" align="left">尾迹检测器</th></tr>
<tr><td>WakeNet</td><td>TGRS’22</td><td>FcaNet-101</td><td>21.11</td><td>41.18</td><td>56.30</td><td>18.78</td><td>49.92</td><td>19.32</td><td>36.61</td><td>51.11</td><td>7.85</td><td>26.53</td><td>78.93</td><td>16.9</td></tr>
<tr><td>Hough-based method†</td><td>RS’22</td><td>—</td><td>2.40</td><td>3.57</td><td>4.47</td><td>2.97</td><td>4.65</td><td>4.27</td><td>7.02</td><td>9.03</td><td>2.33</td><td>3.54</td><td>—</td><td>—</td></tr>
<tr><th colspan="15" align="left">顶点–射线表示</th></tr>
<tr><td><strong>ApexDet (Ours)</strong></td><td>—</td><td>HGNetv2-B0</td><td><strong>88.64</strong></td><td><strong>92.18</strong></td><td><strong>93.78</strong></td><td><strong>90.37</strong></td><td><strong>94.14</strong></td><td><strong>91.16</strong></td><td><strong>94.67</strong></td><td><strong>95.79</strong></td><td><strong>91.24</strong></td><td><strong>95.04</strong></td><td>13.26</td><td>29.5</td></tr>
</tbody>
</table>

† Hough 方法由 SAR 图像算法适配而来，以尾迹线交点定位船舶，在验证集上按 Hard AP@8 调参，无需训练权重。WakeNet 沿用论文表中的尾迹顶点评测口径，详见补充材料。

## 检测结果可视化

[![论文图 6，四个场景中的原图、人工标注及七种检测器的预测结果](assets/wakeship-comparison.jpeg)](assets/wakeship-comparison.jpeg)

*论文图 6。每行对应一个场景，首列黄框标出右侧各列的放大区域，红色虚线圈标记漏检。点击图片可查看完整分辨率。*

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

## 训练与混合监督

| 配置 | 训练监督 | 输入分辨率 |
| --- | --- | --- |
| [论文表 1 的 ApexDet](configs/apexdet_wakeship.yml) | 与尾迹配对的船位和射线 | 768 × 768 |
| [混合监督](configs/apexdet_mixed.yml) | 所有符合条件的船体都监督位置，有射线标注时再监督方向 | 768 × 768 |
| [混合监督，640](configs/apexdet_mixed_640.yml) | 沿用相同的混合监督标注 | 640 × 640 |

只有船体标注时，设置 `ray_valid: false`。匈牙利匹配、各层解码器损失和稠密候选分支的损失都会跳过该目标的射线项，同时保留分类和位置监督。

[训练指南](docs/training.zh-CN.md)介绍了训练命令、标注格式和权重选择方法。混合监督提供训练配置，640 版本与论文表 7 原始实验的一致性尚未核实。

## 论文与代码对照

| 论文模块 | 代码实现 |
| --- | --- |
| ApexDet | [模型](apexdet/models/apex_ray/model.py) · [解码器](apexdet/models/apex_ray/decoder.py) |
| 射线条件几何注意力（RCGA） | [采样与注意力](apexdet/models/apex_ray/rcga.py) · [多尺度特征聚合](apexdet/models/dfine/dfine_decoder.py) |
| 顶点锚定的查询初始化（AQI） | [稠密候选与查询初始化](apexdet/models/apex_ray/query_initialization.py) |
| 顶点–射线几何表示 | [位置编码](apexdet/models/apex_ray/position_embedding.py) · [射线距离](apexdet/models/geometry/geometry.py) |
| 整体实例匹配与优化 | [匹配器](apexdet/models/geometry/matcher.py) · [损失函数](apexdet/models/apex_ray/criterion.py) · [监督掩码](apexdet/models/geometry/supervision.py) |

## 权重与致谢

[表 1 权重索引](docs/table1.csv)按方法和骨干网络列出选用轮次、文件名、张量所在字段和 SHA-256 校验值。轮次从 1 开始计数。ApexDet 使用第 106 轮的 EMA 权重。加载前请核对下载文件的校验值。

本项目基于 D-FINE 和 RT-DETR 开发，源码和[许可证](LICENSE)保留了上游声明。基线预测导出脚本使用 [Oriented-DETR](https://github.com/zhaozeyang108/Oriented-DETR) 的实现。
