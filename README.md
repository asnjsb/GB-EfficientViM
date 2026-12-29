# GB-EfficientViM

在 CIFAR-100 上用两个独立增强视图进行粒球对比学习。项目包含官方 EfficientViM-M1 上的主实验、标签平滑和原型约束对照，以及缩小版网络上的梯度消融。

## 主要结果

使用相同双视图采样和 50 轮训练预算，粒球组峰值验证 Top-1 比交叉熵组高 **1.54 个百分点**。结果来自单个随机种子 42，按最佳验证 Top-1 选取权重，Top-5 取同一轮。所有数值为验证集成绩，不能视为独立测试集结果。

| 模式 | 训练方法 | 标签平滑 | 最佳轮次 | Top-1 (%) | Top-5 (%) |
|---|---|---:|---:|---:|---:|
| ce | 双视图交叉熵 | 0 | 50 | 58.38 | 83.96 |
| ball | 双视图粒球 | 0 | 47 | **59.92** | **84.84** |
| single | 单视图交叉熵 | 0.1 | 48 | 56.72 | 80.66 |
| proto | 单视图加原型 | 0.1 | 29 | 54.48 | 80.74 |
| dual | 双视图粒球 | 0.1 | 47 | 59.12 | 81.20 |
| combo | 双视图粒球加原型 | 0.1 | 17 | 58.52 | 84.60 |

[主实验汇总](results/m1.csv) 由服务器各组训练记录核对摘录。服务器逐轮日志、模型权重和训练数据未随仓库分发。下图来自本地 **Mini 消融**，两种骨干的训练条件不同。

![Mini validation curves](docs/mini.png)

## 快速开始

从仓库根目录运行，建议 Python 3.10 和独立虚拟环境。完整训练需要 CUDA。先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装匹配显卡的 PyTorch 2.7.0 和 torchvision 0.22.0，再执行以下命令。

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python prepare.py
python train_m1.py --mode ball --pilot
~~~

单元测试仅用合成输入和索引，无须下载数据。prepare.py 通过 torchvision 下载 CIFAR-100。已有数据时，将环境变量 CIFAR_ROOT 设为包含 cifar-100-python 的目录，默认是 data/。CPU 试跑每轮取两个训练批次、100 张验证图，只用于检查流程。需要足够的内存。仅查看已有曲线可运行 python plot.py。

### 重现实验

~~~bash
python train_m1.py --mode ce
python train_m1.py --mode ball
python evaluate_m1.py outputs/m1/ball/best.pt
~~~

补充实验将 --mode 依次改为 single、proto、dual、combo。默认从头训练。每组的 metrics.csv 依次记录轮次、Top-1 比例、Top-5 比例、耗时秒数，无表头。best.pt 用于验证，last.pt 用于继续训练。同一模式会自动恢复本机生成的断点。新实验请先移走对应输出目录，不要加载来源不明的断点。

### 本地消融

~~~bash
python train_mini.py
python evaluate_mini.py
python examples.py
~~~

按顺序训练 ball、ce、supcon、stop 四组各 20 轮。输出写入 outputs/mini/，示例图写入 outputs/examples.png。完成标记存在时跳过对应组。原始[逐轮记录与汇总](results/mini/)独立保留。配对检验基于同一验证集，仅供探索。

## 方法与实现

- [gb/contrast.py](gb/contrast.py) 每批 10 类，每类 10 张原图，按同一顺序产生两个独立增强视图。最远点二分后，仅当两子群各至少 2 个样本且组间离差占比超过 0.20 时保留划分。成员分配不求导，球心从原始特征计算。
- 同类跨视图球的共享编号数除以较小球大小，超过 0.1 的配对按行归一化。异类球作负例。两方向损失取平均，温度 0.12，辅助项系数 0.2。stop 仅截断每个方向的目标侧梯度。
- [gb/prototypes.py](gb/prototypes.py) 从第 4 轮开始用上一轮的特征建立冻结原型。combo 将原型项和双视图项分别乘 0.2 后加入分类损失。
- [splits/cifar100.csv](splits/cifar100.csv) 每行对应一个类别，按原实验保存的索引顺序，前 450 个训练，后 50 个验证。总计 45000/5000。仅含索引。
- M1 输入 224×224，AdamW 初始学习率 0.001，余弦退火。原实验平台为 RTX 4090、Python 3.8、torch 2.0.0+cu118、torchvision 0.15.1、timm 0.9.16。Mini 使用 32×32 图像和 RTX 3050 Laptop。仓库统一了路径、数据划分读取和粒球代码，未重跑全部服务器训练，跨版本结果可能略有变化。

## 来源与许可

[EfficientViM](https://github.com/mlvlab/EfficientViM) 来自 MLVLab，见 [CVPR 2025 论文](https://arxiv.org/abs/2411.15241)。third_party/efficientvim 下保留作者的 [MIT 许可证](third_party/efficientvim/LICENSE)。为简化训练依赖，fvcore 改为仅在统计 FLOPs 时导入。此许可证仅适用于对应第三方文件。

跨视图关系参考 [MGBCC 论文](https://arxiv.org/abs/2412.13550) 与[源码](https://github.com/poensu/mgbcc_main/tree/9713bbbe7cf219abd2146670dd8d8f57b9c1ea13)，本项目按监督分类任务重新编写。批内对比参考 [Supervised Contrastive Learning](https://papers.nips.cc/paper_files/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html)。[CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html) 由原作者提供。代码与文档整理使用了 Codex 辅助。

## ImageNet-1K 单卡实验（开发中）

[训练入口](imagenet/main.py) 基于 [MLVLab 官方分类代码](https://github.com/mlvlab/EfficientViM/tree/304340cb9c339b61669250d058525c9cdadd5e93/classification)，保留了[上游许可证](imagenet/LICENSE)。新增 [paired.py](imagenet/paired.py) 实现每批 10 类、每类 10 张原图的双视图采样与粒球损失。已用随机输入检查前向和反向传播，真实数据训练尚未验证。

在 Linux 下安装匹配 GPU 的 PyTorch 和 torchvision，准备含 train 和 val 的 ImageFolder 目录，每个子目录含 1000 个类别文件夹。以下为三个独立的 300 轮实验，请按需单独执行。

```bash
python -m pip install -r imagenet/requirements.txt
bash imagenet/run.sh official /path/to/imagenet
bash imagenet/run.sh ce /path/to/imagenet
bash imagenet/run.sh ball /path/to/imagenet
```

official 使用单卡梯度累积近似原论文的总批量。ce 和 ball 均关闭 Mixup 与 CutMix，采用相同的双视图采样。比较这两组可估计粒球损失的作用。
