# ddpm

ddpm从0到1

---

训练环境：

Python 环境检查
Torch: 2.10.0+cu128
Torchvision: 0.25.0+cu128
NumPy: 2.3.5
CUDA Available: True
GPU: Tesla V100-SXM2-32GB
GPU Memory: 31.73 GB
CUDA Runtime: 12.8
Tensor Device: cuda:0
Tensor Shape: torch.Size([128, 3, 32, 32])

------

正常训练执行脚本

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
