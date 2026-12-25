# 从零实现 DDPM：CIFAR-10 图像生成

这是一个教学型、可复现的 PyTorch 项目：不使用 Hugging Face Diffusers 等现成扩散框架，自己实现高斯正向扩散、时间步条件 U-Net、epsilon-prediction 训练目标以及 DDPM 反向采样。

> 项目定位：先跑通完整闭环，再逐步扩大训练规模。代码默认是 CIFAR-10 无条件生成（不使用类别标签）。小型教学 U-Net 的最终视觉质量取决于训练时长、算力和超参数；不要把它与论文中经过大规模调参的最佳 FID 直接比较。

## 1. 项目目录

```text
ddpm_cifar10/
├── README.md
├── requirements.txt
├── train.py                 # 训练入口：采样 t、加噪、预测噪声、反向传播、EMA、保存 ckpt
├── sample.py                # 从高斯噪声开始，执行完整反向采样
├── visualize_forward.py     # 可视化 x_0 -> x_t 的正向加噪过程
├── evaluate_fid.py          # 可选：计算 CIFAR-10 测试集上的 FID
├── src/
│   ├── data.py              # CIFAR-10 DataLoader
│   ├── model.py             # 时间步嵌入 + ResBlock + Attention + U-Net
│   ├── diffusion.py         # beta/alpha 系数、q_sample、MSE、p_sample、sample
│   └── utils.py             # 随机种子、EMA、checkpoint、图片网格
├── tests/
│   └── test_shapes.py       # 基本形状、前向加噪和 loss smoke tests
├── data/                    # 首次运行时自动下载数据（不会打包进项目）
└── outputs/                 # checkpoint、训练日志和生成图片
```

## 2. 环境安装

建议 Python 3.10 或 3.11。先创建虚拟环境：

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

PyTorch 请根据机器的 CUDA / ROCm / CPU 环境选择对应安装命令：

- [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/)
- [Torchvision CIFAR-10 数据集说明](https://docs.pytorch.org/vision/master/generated/torchvision.datasets.CIFAR10.html)

快速检查环境：

```bash
python - <<'PY'
import torch, torchvision
print('torch:', torch.__version__)
print('torchvision:', torchvision.__version__)
print('cuda available:', torch.cuda.is_available())
PY
```

## 3. 先用最小配置跑通

第一次建议只跑 1 个 epoch、较小 batch 和较少扩散步数，目的是检查数据、网络、loss、checkpoint 是否连通：

```bash
python train.py \
  --epochs 1 \
  --batch-size 32 \
  --num-workers 0 \
  --timesteps 100 \
  --base-channels 32 \
  --sample-every 1
```

运行单元测试（不需要下载 CIFAR-10）：

```bash
python -m pytest -q
```

训练结束后应该看到：

```text
outputs/last.pt
outputs/train_log.csv
outputs/samples_epoch_0001.png
```

注意：这个 smoke test 只验证实现闭环，不代表生成质量已经收敛。少量时间步和少量训练轮数只能得到很粗糙的结果。

## 4. 正式训练建议

有 NVIDIA GPU 时，可从下面的配置起步：

```bash
python train.py \
  --epochs 100 \
  --batch-size 128 \
  --num-workers 4 \
  --timesteps 1000 \
  --base-channels 64 \
  --lr 2e-4 \
  --ema-decay 0.9999 \
  --sample-every 10 \
  --amp
```

没有 CUDA 时去掉 `--amp`，并适当降低 `--batch-size`。Windows、Mac 或 DataLoader 报多进程错误时先设置 `--num-workers 0`。

参数含义：

| 参数              | 默认值 | 作用                            |
| ----------------- | -----: | ------------------------------- |
| `epochs`        |    100 | 遍历完整训练集的次数            |
| `batch-size`    |    128 | 每次参数更新使用的图片数        |
| `timesteps`     |   1000 | 正向/反向扩散总步数 T           |
| `base-channels` |     64 | U-Net 基础通道数，越大模型越重  |
| `lr`            |   2e-4 | AdamW 学习率                    |
| `ema-decay`     | 0.9999 | 指数移动平均模型的衰减系数      |
| `sample-every`  |     10 | 每隔多少 epoch 保存一次生成样本 |
| `amp`           |  false | 仅 CUDA 使用混合精度            |

每个 epoch 结束会更新 `outputs/last.pt`，所以可以断点续训：

```bash
python train.py --epochs 200 --resume outputs/last.pt --batch-size 128 --amp
```

`--epochs 200` 表示训练总 epoch 数目标为 200，而不是在已有 epoch 上再加 200。

## 5. 生成图片

```bash
python sample.py \
  --checkpoint outputs/last.pt \
  --num-images 64 \
  --batch-size 32 \
  --output outputs/generated.png
```

程序默认优先加载 EMA 权重。输出图片是 8 列网格。DDPM ancestral sampler 会执行 checkpoint 中配置的完整 T 步；T=1000 时每张图需要 1000 次 U-Net 前向计算，因此采样通常比单次分类预测慢很多。

## 6. 可视化正向扩散

```bash
python visualize_forward.py --output outputs/forward_process.png
```

输出从同一张真实图片出发，在不同 t 下加入固定噪声的结果。用固定噪声是为了让横向对比主要体现时间步的变化，而不是每列噪声都随机变化。

## 7. 可选：FID 评估

FID 需要额外依赖：

```bash
pip install 'torchmetrics[image]' torch-fidelity
python evaluate_fid.py \
  --checkpoint outputs/last.pt \
  --num-real 10000 \
  --num-fake 10000 \
  --batch-size 64
```

建议所有实验使用相同的真实图片数量、生成图片数量、图像预处理和 FID 实现。FID 越低通常表示生成分布与真实分布越接近，但 FID 不能替代人工检查；小数据量、较低分辨率和不同 Inception 实现都可能影响数值。不要将本项目的评估结果与论文报告值不加条件地横向比较。

## 8. 算法与代码一一对应

### 8.1 正向过程：一次性得到任意时刻的加噪图片

定义：

\[
\alpha_t=1-\beta_t, \qquad \bar\alpha_t=\prod_{s=1}^{t}\alpha_s
\]

则：

\[
q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,
(1-\bar\alpha_t)I)
\]

重参数化后：

\[
x_t=\sqrt{\bar\alpha_t}x_0+
\sqrt{1-\bar\alpha_t}\epsilon,\quad \epsilon\sim\mathcal N(0,I)
\]

对应 `src/diffusion.py::q_sample`。训练时每张图随机采样一个 t，因此不需要逐张图真正循环加噪 1000 次。

### 8.2 网络：预测噪声，而不是直接输出干净图片

网络输入：

- `x_t`：形状 `[B, 3, 32, 32]` 的加噪图片；
- `t`：形状 `[B]` 的整数时间步。

网络输出：

- `predicted_noise`：形状 `[B, 3, 32, 32]`，与真实噪声同形状。

`src/model.py` 包含正弦时间步嵌入、残差块、8×8 特征层的自注意力、U-Net 下采样和上采样跳跃连接。

当前实现的参数量约为：`base_channels=32` 时 1.45M，`base_channels=64` 时 5.77M（按本项目代码统计）。

### 8.3 训练目标

\[
L_{simple}=\mathbb E_{x_0,t,\epsilon}
[\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2]
\]

对应 `src/diffusion.py::training_loss`。真实噪声是监督标签，模型预测噪声是预测值，使用 MSE 优化。

### 8.4 反向采样

从：

\[
x_T\sim\mathcal N(0,I)
\]

开始，循环执行模型预测和后验采样：

\[
\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}
\epsilon_\theta(x_t,t)\right)
\]

\[
x_{t-1}=\mu_\theta(x_t,t)+\sigma_t z,
\quad z\sim\mathcal N(0,I)
\]

当 t=0 时不再加随机噪声。对应 `src/diffusion.py::p_sample` 与 `sample`。

## 9. 做实验时，建议记录哪些东西

至少记录以下信息，便于复现和 PPT 汇报：

1. 环境：GPU 型号、显存、PyTorch / Torchvision 版本。
2. 数据：CIFAR-10，训练集/测试集，图像归一化到 [-1, 1]。
3. 模型：base channels、U-Net 参数量、是否使用 8×8 attention。
4. 训练：epoch、batch size、learning rate、T、EMA decay、训练耗时。
5. 结果：loss 曲线、正向加噪图、生成样本网格、FID（如有）。
6. 对照：至少比较 100/500/1000 diffusion steps 或不同训练轮数；每次只改变一个关键因素。

建议实验表：

| 实验      |    T | base channels | epochs | batch | EMA | MSE（最后 5 epoch 均值） |  FID | 观察       |
| --------- | ---: | ------------: | -----: | ----: | --- | -----------------------: | ---: | ---------- |
| A（调试） |  100 |            32 |      1 |    32 | 是  |                     待填 |   — | 只验证流程 |
| B（基线） | 1000 |            64 |    100 |   128 | 是  |                     待填 | 待测 | 主实验     |
| C（消融） |  500 |            64 |    100 |   128 | 是  |                     待填 | 待测 | 只改变 T   |

## 10. 常见问题排查

- **图片全黑/颜色异常**：检查训练输入是否归一化到 [-1, 1]；保存图片时是否正确反归一化。
- **loss 不下降**：先检查 `x_t`、`noise`、`predicted_noise` 的 shape 是否一致；检查时间步是否为 `[B]` 的 long tensor。
- **CUDA OOM**：先减小 batch size，再减小 base channels；也可以打开 `--amp`。
- **样本长期像噪声**：训练轮数可能不够；检查采样时是否加载了正确 checkpoint 和 EMA 权重；检查 beta schedule 与训练配置是否一致。
- **采样耗时过长**：标准 DDPM 要执行 T 次网络前向；先用小 T 调试，不要把少步数调试结果当作正式质量。
- **训练集泄漏/评估不公平**：FID 使用 CIFAR-10 test split；所有对比实验使用相同 real/fake 样本数和评估流程。

## 11. 推荐汇报结构

可使用同目录提供的 `DDPM_CIFAR10_Project_Template.pptx`：项目目标、DDPM 原理、正向过程、反向过程、U-Net 设计、训练实现、实验设置、结果展示、消融分析、问题与改进、总结。模板中的图片与指标区域均为占位区域，训练完成后替换成 `outputs/` 中的真实结果。

## 12. 参考资料

- Ho, Jain, Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020: https://arxiv.org/abs/2006.11239
- Torchvision CIFAR-10 API: https://docs.pytorch.org/vision/master/generated/torchvision.datasets.CIFAR10.html
- PyTorch installation selector: https://pytorch.org/get-started/locally/
