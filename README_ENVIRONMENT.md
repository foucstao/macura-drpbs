# macura 环境安装说明

本文记录从 Python 3.8 空环境开始，逐步安装 macura 运行环境的方法。该方法不使用
`environment_v100.yaml` 一次性创建环境，以便在依赖冲突时定位具体步骤。

最终安装策略如下：

- Python、NumPy、SciPy、Pandas 和 Matplotlib 使用 Conda 安装；
- PyTorch 使用 pip 从 PyTorch 官方 CUDA 11.7 软件源安装；
- Gymnasium、MuJoCo 及其他 Python 库使用 pip 安装；
- 无显示器服务器上的 MuJoCo 使用 OSMesa 后端。

## 1. 检查磁盘和显卡

PyTorch 安装过程需要较多临时空间，建议系统盘至少保留 8～10 GB。

```bash
df -h
df -ih
nvidia-smi
```

## 2. 创建 Python 3.8 空环境

```bash
conda create -n macura_v100 -c conda-forge python=3.8 pip -y
conda activate macura_v100

python --version
python -m pip install --upgrade pip setuptools wheel
```

如果经典 Conda 求解器很慢，可以启用 libmamba：

```bash
conda activate base
conda install -n base conda-libmamba-solver -y
conda config --set solver libmamba
conda activate macura_v100
```

## 3. 使用 Conda 安装科学计算库

逐个安装便于发现具体的依赖冲突：

```bash
conda install -c conda-forge numpy=1.23.5 -y
conda install -c conda-forge scipy=1.10.1 -y
conda install -c conda-forge pandas=2.0.3 -y
conda install -c conda-forge matplotlib=3.7.5 -y
```

检查版本：

```bash
python -c "import numpy, scipy, pandas, matplotlib; print(numpy.__version__, scipy.__version__, pandas.__version__, matplotlib.__version__)"
```

## 4. 使用 pip 安装 PyTorch 2.0.1

不要再通过 Conda 安装 `pytorch` 或 `pytorch-cuda`。使用 PyTorch 官方 CUDA 11.7
wheel，可以避开 Conda 版 PyTorch 与 Intel MKL 之间的
`iJIT_NotifyEvent` 动态库冲突。

如果环境中曾安装过 Conda 版 PyTorch，先清除它：

```bash
conda remove pytorch pytorch-cuda -y
python -m pip uninstall torch triton -y
```

全新环境可以直接执行：

```bash
python -m pip install --no-cache-dir \
  torch==2.0.1+cu117 \
  --index-url https://download.pytorch.org/whl/cu117
```

验证 PyTorch 和 GPU：

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA runtime:', torch.version.cuda); print('GPU available:', torch.cuda.is_available())"
```

正常情况下应看到 PyTorch 为 `2.0.1+cu117`、CUDA 为 `11.7`，并且
`GPU available` 为 `True`。

## 5. 使用 pip 安装项目依赖

```bash
python -m pip install gymnasium==0.28.1
python -m pip install mujoco==2.2.1
python -m pip install hydra-core==1.3.2
python -m pip install omegaconf==2.3.0
python -m pip install colorednoise==2.2.0
python -m pip install opencv-python-headless==4.8.0.74
python -m pip install termcolor==2.4.0
python -m pip install tqdm==4.67.1
python -m pip install wandb==0.19.0
python -m pip install pytest==8.3.5
```

注意：原 `environment_v100.yaml` 中的 `omegaconf==2.3.1` 不可用，这里使用
`omegaconf==2.3.0`。

检查 pip 依赖是否完整：

```bash
python -m pip check
```

## 6. 配置服务器上的 MuJoCo

无桌面服务器推荐使用 OSMesa，以避免 EGL 动态库不可用的问题。

```bash
apt-get update
apt-get install -y libosmesa6 libosmesa6-dev libgl1-mesa-glx
```

确保 MuJoCo 和 PyOpenGL 使用相同的后端：

```bash
conda env config vars unset MUJOCO_GL
conda env config vars unset PYOPENGL_PLATFORM
conda env config vars set MUJOCO_GL=osmesa
conda env config vars set PYOPENGL_PLATFORM=osmesa

conda deactivate
conda activate macura_v100
```

检查并测试：

```bash
echo "$MUJOCO_GL"
echo "$PYOPENGL_PLATFORM"
python -c "import mujoco; print('MuJoCo:', mujoco.__version__)"
```

两个环境变量都应输出 `osmesa`。如果不需要渲染或录制视频，也可以取消这两个
变量：

```bash
conda env config vars unset MUJOCO_GL
conda env config vars unset PYOPENGL_PLATFORM
conda deactivate
conda activate macura_v100
```


## 8. 运行项目

在项目根目录执行：

```bash
conda activate macura_v100
bash shell/GPU1_DRPBS.sh
```

如果启动参数中使用 `overrides.exploration_type_env`，有效值为 `pink`、`white`
或 `det`。例如：

```bash
overrides.exploration_type_env=pink
```

不能写成 `pinl`，否则程序会主动抛出 `NotImplementedError`。

## 9. 常见问题

### Conda 长时间停在 Solving environment

使用 libmamba 求解器，或者保持逐个安装依赖。不要同时混用大量 channel 安装
PyTorch。

### No space left on device

这是磁盘空间不足，不是 Python 依赖错误。清理缓存后重新安装：

```bash
python -m pip cache purge
conda clean --all -y
rm -rf /tmp/pip-*
```

重新安装 PyTorch 时继续使用 `--no-cache-dir`。

### libtorch_cpu.so: undefined symbol: iJIT_NotifyEvent

通常由 Conda 版 PyTorch 与 MKL 不兼容引起。卸载 Conda 版 PyTorch，并按照第 4
节安装 pip 官方 CUDA 11.7 wheel。

### EGL 或 OSMesa 报错

检查以下两个变量是否一致：

```bash
echo "$MUJOCO_GL"
echo "$PYOPENGL_PLATFORM"
```

不要将一个设置为 `egl`、另一个设置为 `osmesa`。

## 10. 保存最终环境信息

安装成功后，可以保存实际安装结果用于排查，但不建议用它替代本文的逐步安装流程：

```bash
conda list > conda_packages_v100.txt
python -m pip freeze > requirements_v100_installed.txt
```
