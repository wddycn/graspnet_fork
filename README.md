# 安装驱动
## 确认显卡和当前驱动状态
在终端输入：
```bash
lspci | grep -i nvidia
```
正常情况应该有输出，说明系统识别到了英伟达显卡

然后执行：
```bash
ubuntu-drivers devices
```
他会告诉你推荐安装哪个官方驱动版本（recommend）
## 确保系统是干净的
先执行：
```bash
dpkg -l | grep nvidia
```
如果什么都没有，直接下一步

如果有看到输出，说明系统不干净，需要先卸载残留:
```bash
sudo apt purge -y '^nvidia-.*' '^libnvidia-.*'

sudo apt autoremove -y
sudo apt autoclean
```
验证是否干净：
```bash
dpkg -l | grep nvidia
```
## 重新生成 initramfs（防止旧模块残留）：
```bash
sudo update-initramfs -u
```
重启：
```bash
sudo reboot
```
重启后，执行：
```bash
lsmod | grep nvidia
```
## 确认 nouveau 已禁用（双保险）
确认这个文件存在且内容正确：
```bash
cat /etc/modprobe.d/blacklist-nouveau.conf
```
应当看到：
```bash
blacklist nouveau
options nouveau modeset=0
```
如果不存在，执行以下操作；若存在，则跳过：
```bash
sudo nano /etc/modprobe.d/blacklist-nouveau.conf
```
在打开的文件中，完整写入以下两行：
```bash
blacklist nouveau
options nouveau modeset=0
```
保存并退出：
- Ctrl + O → 回车
- Ctrl + X
更新 initramfs（非常关键）
```bash
更新 initramfs（非常关键）
```
立即重启:
```bash
sudo reboot
```
重启后验证 nouveau 是否真的被禁用:
```bash
lsmod | grep nouveau
```
正常情况下是空的
## 安装 NVIDIA 官方推荐驱动（580）
```bash
sudo apt update
sudo apt install -y nvidia-driver-580
```
安装完成后重启：
```bash
sudo reboot
```
重启后执行：
```bash
nvidia-smi
```
# 虚拟环境下安装pytorch（cuda11.6）
进入虚拟环境下之后直接执行：
```bash
pip install --no-cache-dir   torch==1.12.1+cu116   torchvision==0.13.1+cu116   torchaudio==0.12.1   --extra-index-url https://download.pytorch.org/whl/cu116
```
验证：
```bash
python - << 'EOF'
import torch
print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("gpu:", torch.cuda.get_device_name(0))
EOF
```
最终打印出版本信息：就说明成功了


# 安装cuda11.7（系统级安装）
## 确保系统干净
执行：
```bash
ls /usr/local | grep cuda
```
正常情况下什么都没有
若有残留：
直接执行（放心，这是标准做法）：
```bash
sudo apt-get --purge remove "*cuda*" "*cublas*" "*cufft*" "*curand*" "*cusolver*" "*cusparse*" "*npp*" "*nvrtc*" "*nvjpeg*"
```
然后：
```bash
sudo apt-get autoremove -y
sudo apt-get autoclean
```
⚠️ 这一步 不会卸载显卡驱动本身，只是 CUDA 相关库。
## 添加 NVIDIA 官方 apt 仓库
```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update
```
安装 CUDA Toolkit 11.7（只装 Toolkit）
```bash
sudo apt install -y cuda-toolkit-11-7
```
设置环境变量（指向 11.7）编辑 ~/.bashrc：在末尾加入:
```bash
export CUDA_HOME=/usr/local/cuda-11.7
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```
然后执行：
```bash
source ~/.bashrc
```
验证 CUDA 11.7:
```bash
nvcc --version
```
# 安装依赖
可以先自己安装torch以及open3d

torch按照上面教的方法安装

Open3d需要单独安装(这样速度快一点)
```bash
cd graspnet-baseline
pip install open3d==0.15.2 -i https://pypi.tuna.tsinghua.edu.cn/simple
```
安装好之后执行：
Install packages via pip.
```bash
pip install -r requirements.txt
```
Compile and install pointnet2 operators (code adapted from [votenet](https://github.com/facebookresearch/votenet)).
```bash
cd pointnet2
python setup.py install
```
Compile and install knn operator (code adapted from [pytorch_knn_cuda](https://github.com/chrischoy/pytorch_knn_cuda)).
```bash
cd knn
python setup.py install
```
Install graspnetAPI for evaluation.
```bash
git clone https://github.com/graspnet/graspnetAPI.git
cd graspnetAPI
pip install .
```
生成标签

从 Google Drive/Baidu Pan 下载
下载到graspnet-baseline目录下：
```
mv tolerance.tar dataset/
cd dataset
tar -xvf tolerance.tar
```
下载权重

预训练权重可以从以下位置下载：
realsense相机的相关的训练权重 checkpoint-rs.tar Google Drive /Baidu Pan
在graspnet-baseline目录下，新建目录/logs/log_kn
```
mkdir -p ./logs/log_kn
mv ./checkpoint-rs.tar ./logs/log_kn/checkpoint.tar
```
**最后可能需要该一行代码：在dataset文件夹里面的graspnet_dataset.py里面的**
```python
from torch._six import container_abcs  # 这是19年的写法
# 改成
import collections.abc as container_abcs
```
运行代码
```bash
sh command_demo.sh
```
大功告成

# 适配自己的相机
## **核心目标是在doc文件夹下准备四个文件**
```
your_data_dir/
├── color.png           # RGB 图（8bit，彩色）
├── depth.png           # 深度图（16bit，单通道）
├── workspace_mask.png  # 工作空间 mask（0/1）
├── meta.mat            # 相机内参
```
color.png以及depth.png可以自己准备，保持分辨率一致，同一帧

meta.mat是内参配置，可以根据我自己写的`yan_generate_meta.py`生成（需要修改偏移量）
```python
import numpy as np
from scipy.io import savemat

# 相机内参（来自 ROS CameraInfo）
fx = 359.58544921875
fy = 359.58544921875
cx = 320.74273681640625
cy = 179.17138671875

intrinsic = np.array([
    [fx, 0.0, cx],
    [0.0, fy, cy],
    [0.0, 0.0, 1.0]
], dtype=np.float32)

meta = {
    'intrinsic_matrix': intrinsic,
    'factor_depth': 1000.0   # 奥比中光：depth 是 mm
}

savemat('/home/ycn/graspnet-baseline/doc/ycn_test_data/meta.mat', meta)
print('meta.mat saved')
```

workspace_mask.png可以根据我自己写的`ycn_generate_workspace_mask.py`生成（可以修改工作空间大小）
```python
import numpy as np
from PIL import Image
import os

# =========================
# 参数配置
# =========================
WIDTH  = 640
HEIGHT = 360

# 工作空间左右裁剪比例（可按需要调整）
# 0.15 表示左右各裁掉 15%
LEFT_RATIO  = 0.15
RIGHT_RATIO = 0.15

# 输出路径
OUT_PATH = "/home/ycn/graspnet-baseline/doc/ycn_test_data/workspace_mask.png"

# =========================
# 生成 workspace mask
# =========================

# 1. 创建全 False 的 bool mask
workspace_mask = np.zeros((HEIGHT, WIDTH), dtype=np.bool_)

# 2. 计算中间有效区域
left  = int(WIDTH * LEFT_RATIO)
right = int(WIDTH * (1.0 - RIGHT_RATIO))

# 3. 设置中间区域为 True
workspace_mask[:, left:right] = True

# =========================
# 保存（关键：保持 bool 语义）
# =========================
img = Image.fromarray(workspace_mask)
img.save(OUT_PATH)

# =========================
# 验证输出
# =========================
m = np.array(Image.open(OUT_PATH))
print("Saved workspace_mask:")
print(" shape :", m.shape)
print(" dtype :", m.dtype)
print(" unique:", np.unique(m))
```

## 写自己的ycn_demo.py
- 复制源码的demo.py，我感觉最好就在根目录下写
- 主要需要修改92行的`图像宽高`，以及200行的`示例数据路径`

## 写自己的ycn_command_demo.sh
- 复制源码的command_demo.sh
- 主要修改CUDA_VISIBLE_DEVICES就行

# 如何获取坐标
在ycn_demo.py里面的demo主程序当中添加以下程序即可
```py
    # 获取最好的一个 grasp 参数
    # 取第一个 grasp，因为已经用score排序过了
    g = gg[0]
    # 抓取中心（相机坐标系）
    t_cam = g.translation  # shape (3,)
    # 旋转矩阵（相机坐标系）
    R_cam = g.rotation_matrix  # shape (3, 3)
    print("t_cam =", t_cam)
    print("R_cam =\n", R_cam)
```

可视化当中的好位姿判断标准（但这只是给人看的，实际还是得看代码算出来的为准）
| Score | 显示颜色  |
| ----- | ----- |
| 最高    | 红 / 橙 |
| 中等    | 黄 / 绿 |
| 很低    | 蓝 / 紫 |



