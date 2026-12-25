# ddpm

从0到1实现DDPM， 数据集是CIFAR-10，

---

## 训练环境：

Python 环境检查
Torch: 2.10.0+cu128
Torchvision: 0.25.0+cu128
NumPy: 2.3.5
CUDA Available: True， 13.0
GPU: Tesla V100-SXM2-32GB
GPU Memory: 31.73 GB
CUDA Runtime: 12.8
Tensor Device: cuda:0
Tensor Shape: torch.Size([128, 3, 32, 32])

---

项目结构


```
ddpm/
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
└── outputs/                 # checkpoint、训练日志和生成图片，训练时产生，git不存该文件
```


---

## 正常训练执行脚本

python train.py
    --epochs 100
    --batch-size 128
    --num-workers 4
    --timesteps 1000
    --base-channels 64
    --lr 2e-4
    --ema-decay 0.9999
    --sample-every 10
    --amp

```shell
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

---

## 生成图片

```shell
python sample.py \
  --checkpoint outputs/last.pt \
  --num-images 64 \
  --batch-size 32 \
  --output outputs/generated.png
```

---
