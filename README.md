

# GEMC:Semi-Supervised Video Object Segmentation with Global Feature Enhancement and Mask Correction

## 总体介绍

该可执行代码是全局特征增强及掩码矫正的半监督视频目标分割方法的pytorch实现

## 依赖环境

你可通过以下命令直接安装相关依赖环境 `pip install -r requirements.txt`

## 结果

### 训练命令

我们使用2张RTX 3090训练，训练命令如下：

在静态数据集上的预训练命令： `CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 python -m torch.distributed.launch --master_port 9842 --nproc_per_node=2 train.py --id retrain_s0 --stage 0`

主训练：`CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4 python -m torch.distributed.launch --master_port 9842 --nproc_per_node=2 train.py --id retrain_s03 --load_network [path_to_trained_s0.pth]  --stage 3`

### 推理

- `eval_davis_2016.py` 用于 DAVIS 2016 validation 集
- `eval_davis.py` 用于 DAVIS 2017 validation and test-dev 集
- `eval_youtube.py` 用于 YouTubeVOS 2018/19 validation 集

 使用命令如下`python eval_davis.py --output [somewhere]` 

## 致谢

本代码建立在公共代码STCN的基础上

感谢[STCN](https://github.com/hkchengrex/STCN),分享代码！

