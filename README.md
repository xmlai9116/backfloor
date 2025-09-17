# 核心文件说明

这个目录包含了论文所需的核心文件。

## 核心文件列表

### 1. 主要脚本文件
- **`ablation_study.py`** - 主要的消融研究脚本，包含3个模型变体
- **`classic_models_comparison.py`** - 经典模型比较脚本，包含8个经典模型

### 2. 数据文件
- **`dataset_train.yaml`** - 数据集配置文件
- **`dataset_train`** - 数据集目录，请联系作者下载数据集

### 3. 论文初稿
- **`ei_paper_chinese.md`** - 论文初稿

## 使用方法

### 准备环境
```bash
conda create -n backfloor python==3.9
pip install -r requirements.txt
```

### 运行经典模型比较
```bash
python classic_models_comparison.py --epochs 100 --batch 2 --img-size 640 --data dataset_train.yaml
```

### 运行消融研究
```bash
**if you only have cpu**
python ablation_study_cpu.py --epochs 100 --batch 2 --img-size 640 --data dataset_train.yaml 
**if you only have gpu**
python ablation_study_gpu.py --epochs 100 --batch 2 --img-size 640 --data dataset_train.yaml 
```

## 模型变体

1. **baseline** - 原始YOLO11n模型
2. **c2f_simam** - 将C2PSA替换为C2f_SimAM
3. **c3k2_cmunext** - 将最后一个C3k2替换为C3k2_CMUNeXt
4. **combined** - 同时应用C2f_SimAM和C3k2_CMUNeXt


## 文件依赖

确保以下目录结构存在：
```
core_files/
├── ablation_study.py
├── classic_models_comparison.py
├── dataset_train.yaml
├── ei_paper_chinese.md
├── diagram_yolo11n.png
├── diagram_c2f_simam.png
├── diagram_c3k2_cmunext.png
├── diagram_combined.png
└── README.md
```

## 注意事项

- 论文起源https://cvmart.net/race/11262/des
- 请联系作者下载数据集





