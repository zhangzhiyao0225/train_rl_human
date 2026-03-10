Setup Environment for `neobot`
===

# 0 Installation

Create a conda environment:

```bash
conda create -n neobot python==3.8
conda activate neobot
conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia
```

Install `isaac_gym`:

```bash
wget https://developer.nvidia.com/isaac-gym-preview-4
tar -xf IsaacGym_Preview_4_Package.tar.gz
cd isaacgym/python && pip install -e .
```

Install `neobot`:

```bash
# Run in the root of this repository
pip install -e .
```

## 0.1 Troubleshooting

1. ImportError: libpython3.8.so.1.0: cannot open shared object file: No such file or directory

Add path:

```bash
mkdir $CONDA_PREFIX/etc/conda/activate.d -p
echo "export LD_LIBRARY_PATH=\$LD_LIBRARY_PATH:$CONDA_PREFIX/lib" >> $CONDA_PREFIX/etc/conda/activate.d/env_vars.sh
```

2. AttributeError: module `numpy` has no attribute `float`

Open `The file in which the error reported`, line 135, change `np.float` to `float`.

3. AttributeError: module `distutils` has no attribute `version`

Install a newer version of torch.

4. Error relating to `libstdc++.so.6`.

```bash
conda install -c conda-forge libstdcxx-ng
```

# 1.1 Usage

Train a locomotion policy:

```bash
python3 neobot/scripts/train.py \
    --task=beta_13dof_msl_efc --max_iterations=20000 \
    --device=cuda:0 \
```

Press `v` to stop rendering and speed up training.

Resume training:

```bash
python3 neobot/scripts/train.py \
    --task=beta_13dof_msl_efc --max_iterations=20000 \
    --device=cuda:0 \
    --resume
```

Play trained policy:

```bash
python3 neobot/scripts/play.py \
    --task=beta_13dof_msl_efc --max_iterations=20000 \
    --device=cuda:0 \
```

Export as onnx policy:

```bash
python3 neobot/scripts/export.py \
    --task=beta_13dof_msl_efc --max_iterations=20000 \
    --device=cuda:0 \
```

