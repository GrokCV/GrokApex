# GrokApex

[简体中文](README.zh-CN.md) · **English**

**Beyond the Visible Hull: A Unified Apex–Ray Representation for Ship Detection**

ApexDet locates a ship with a single point and describes its wake with two directed rays. When only the hull is annotated, the ship center still supervises detection. The model receives no ray target for that instance.

[Checkpoints](https://github.com/GrokCV/GrokApex/releases) · [Evaluation protocol](docs/evaluation.md) · [Training and mixed supervision](docs/training.md) · [Model code](apexdet/models/apex_ray/model.py)

[![ApexDet architecture showing AQI and RCGA](assets/apexdet-overview.png)](assets/apexdet-overview.png)

*Figure 3. AQI initializes candidate ship locations and ray pairs. RCGA samples features near each apex and along its rays as the decoder refines the geometry.*

## WakeShip dataset

Download `WakeShip.zip` from Google Drive and extract it into the repository’s `data/` directory. The extracted `data/WakeShip/` directory contains images under `images/`, JSONL annotations under `annotations/`, and split lists under `splits/`. See `ANNOTATION_FORMAT.md` in the archive for the hull boxes, wake rays, and pairing fields.

[Download WakeShip.zip (6.58 GiB)](https://drive.google.com/file/d/17h8HjNNRtPRUuUfS5JqXRAcg8_jH-xc5/view?usp=drive_link)

### Image lists used in the paper

Each line is a path relative to `data/WakeShip/images/`, in the original experiment order. Run this example from the repository root to get the paths of the Table 1 test images.

| Split | Images |
| --- | ---: |
| [Table 1 training](data/splits/table1_train.txt) | 8,764 |
| [Table 1 validation](data/splits/table1_val.txt) | 2,922 |
| [Table 1 test](data/splits/table1_test.txt) | 2,922 |
| [Mixed-supervision training](data/splits/mixed_train.txt) | 8,748 |

```python
from pathlib import Path

image_root = Path("data/WakeShip/images")
index = Path("data/splits/table1_test.txt")
image_paths = [image_root / name for name in index.read_text(encoding="utf-8").splitlines()]
```

Use the image lists to run inference. Scoring Table 1 also requires the evaluation targets and ignore regions from the experiment archive. See the [evaluation guide](docs/evaluation.md).

## WakeShip results

Table 1 reports ship localization on 2,922 test images for 32 methods. Hard covers targets with difficult-to-resolve hull outlines. Full includes Hard. AP and recall are percentages. The suffixes @8, @12 and @16 give the distance tolerance in original-image pixels. R@8 and R@16 use a budget of 0.1 false positives per image.

[Full table and checkpoint index](docs/table1.csv) · [Checkpoints](https://github.com/GrokCV/GrokApex/releases)

<table>
<thead>
<tr><th rowspan="2">Method</th><th rowspan="2">Venue</th><th rowspan="2">Backbone</th><th colspan="5">Hard</th><th colspan="5">Full</th><th rowspan="2">Params (M)</th><th rowspan="2">FPS</th></tr>
<tr><th>AP@8</th><th>AP@12</th><th>AP@16</th><th>R@8</th><th>R@16</th><th>AP@8</th><th>AP@12</th><th>AP@16</th><th>R@8</th><th>R@16</th></tr>
</thead>
<tbody>
<tr><th colspan="15" align="left">Hull-box detectors</th></tr>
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
<tr><th colspan="15" align="left">Wake detectors</th></tr>
<tr><td>WakeNet</td><td>TGRS’22</td><td>FcaNet-101</td><td>21.11</td><td>41.18</td><td>56.30</td><td>18.78</td><td>49.92</td><td>19.32</td><td>36.61</td><td>51.11</td><td>7.85</td><td>26.53</td><td>78.93</td><td>16.9</td></tr>
<tr><td>Hough-based method†</td><td>RS’22</td><td>—</td><td>2.40</td><td>3.57</td><td>4.47</td><td>2.97</td><td>4.65</td><td>4.27</td><td>7.02</td><td>9.03</td><td>2.33</td><td>3.54</td><td>—</td><td>—</td></tr>
<tr><th colspan="15" align="left">Apex–Ray representation</th></tr>
<tr><td><strong>ApexDet (Ours)</strong></td><td>—</td><td>HGNetv2-B0</td><td><strong>88.64</strong></td><td><strong>92.18</strong></td><td><strong>93.78</strong></td><td><strong>90.37</strong></td><td><strong>94.14</strong></td><td><strong>91.16</strong></td><td><strong>94.67</strong></td><td><strong>95.79</strong></td><td><strong>91.24</strong></td><td><strong>95.04</strong></td><td>13.26</td><td>29.5</td></tr>
</tbody>
</table>

† The Hough method adapts a SAR algorithm to optical imagery. It uses wake-line intersections for localization and was tuned on validation Hard AP@8. It has no learned weights. WakeNet uses the wake-apex evaluation protocol reported in the paper. See the supplement for details.

## Detection examples

[![Figure 6 with the input, ground truth and all seven detectors across four scenes](assets/wakeship-comparison.jpeg)](assets/wakeship-comparison.jpeg)

*Figure 6. Each row shows a different scene. Yellow boxes in the first column mark the areas enlarged to the right. Dashed red circles mark missed ships. Select the image for full resolution.*

## Run ApexDet on one image

Use Python 3.11 with PyTorch 2.5.1 and torchvision 0.20.1. Save the ApexDet checkpoint in `weights/` and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python predict.py example.jpg --weights weights/apexdet_wakeship_table1_ema.pth
```

For CPU inference, append `--device cpu`. Each detection has the same index in `scores`, `apex` and `rays`. The apex is an `[x, y]` point in the original image. The rays are an unordered pair of signed unit vectors on the resized image. For a non-square original image, multiply their components by the original width and height, then normalize.

## Train with or without ray labels

| Configuration | Training supervision | Input |
| --- | --- | --- |
| [ApexDet, Table 1](configs/apexdet_wakeship.yml) | Wake-paired points and rays | 768 × 768 |
| [Mixed supervision](configs/apexdet_mixed.yml) | Points for all eligible hulls, rays where available | 768 × 768 |
| [Mixed supervision, 640](configs/apexdet_mixed_640.yml) | Same training annotations at a different resolution | 640 × 640 |

For hull-only instances, `ray_valid: false` removes the ray term from Hungarian matching, the decoder losses at every layer and the dense proposal loss. Classification and position supervision remain active. See [training](docs/training.md) for commands, data formats and checkpoint selection. The mixed configurations are provided for training. The 640-pixel variant has not been validated against Table 7.

## Paper to code

| Component | Implementation |
| --- | --- |
| ApexDet | [Model](apexdet/models/apex_ray/model.py) · [Decoder](apexdet/models/apex_ray/decoder.py) |
| Ray-Conditioned Geometric Attention (RCGA) | [Sampling and attention](apexdet/models/apex_ray/rcga.py) · [Aggregation](apexdet/models/dfine/dfine_decoder.py) |
| Apex-Anchored Query Initialization (AQI) | [Dense proposals and query initialization](apexdet/models/apex_ray/query_initialization.py) |
| Apex–Ray geometry | [Position embedding](apexdet/models/apex_ray/position_embedding.py) · [Ray distances](apexdet/models/geometry/geometry.py) |
| Whole-instance optimization | [Matcher](apexdet/models/geometry/matcher.py) · [Losses](apexdet/models/apex_ray/criterion.py) · [Supervision masks](apexdet/models/geometry/supervision.py) |

## Checkpoints and credits

The [Table 1 checkpoint index](docs/table1.csv) lists the selected epoch, filename, tensor key and SHA-256 digest for each available model and backbone. Epochs start at 1. ApexDet uses the EMA weights from epoch 106. Verify file checksums before loading.

The implementation builds on D-FINE and RT-DETR. Upstream notices are preserved in the source and [license](LICENSE). The baseline exporter uses the [Oriented-DETR](https://github.com/zhaozeyang108/Oriented-DETR) implementation.
