无人机电力设备巡检数据集


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/69f4a49b9c174985a9584d15cf2387d3.png)

### 高压输电线路巡检数据集

| 项目 | 内容 |
|------|------|
| **数据集名称** | 高压输电线路巡检数据集 |
| **总图像数量** | 超过 12,000 张 |
| **图像分辨率** | 1K 清晰度
| **总内存大小** | 约 40 GB |
| **标注格式** | 包括 `.txt` 格式标签文件（为YOLO格式或其他目标检测模型使用的文本格式） |
| **适用任务** | 高压输电线路组件识别、故障检测等 |
| **适用模型** | 适用于多种目标检测模型如YOLO、SSD、Faster R-CNN等 |


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5ff34cf7e0924f86b4053ba06f625502.png)


### 电力分合刀闸开关数据集分类表

| 编码 | 名称 |
|------|------|
| GD01 | 防振锤 |
| GS01 | 四分裂方框跳线间隔棒 |
| II01 | 复合绝缘子 |
| II02 | 陶瓷绝缘子 |
| II03 | 悬式绝缘子 |
| IX01 | 悬垂线夹（带碗头挂板） |
| IX02 | 三角连板 |
| IX03 | 联板（LK） |
| IX04 | 重锤片 |
| IX05 | 联结连接金具 |
| IX06 | 调整板（DB） |
| IR01 | 防震环 |
| GC01 | 悬垂线夹（中心回旋式） |
| IS01 | 球窝连接 |
| IS02 | 环型连接 |
| IS03 | 槽型连接 |
| IS04 | 挂环（U 型） |
| ON01 | 鸟巢 |
| GC07 | 楔形线夹 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e1a787698832404fb207119da95eaf6a.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e72af04106ae4b8ca5a467af158a53e8.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7bf1a97d3f4f4f48a2e6369e84112b6f.png)
使用YOLOv8进行目标检测。以下是详细的步骤和代码示例，包括环境搭建、数据准备、模型训练、推理和评估。

### 1. 环境搭建

#### 安装CUDA驱动
确保你的系统已经安装了适合你GPU型号的CUDA驱动。你可以从[NVIDIA官方网站](https://developer.nvidia.com/cuda-downloads)下载并安装最新的稳定版本。

#### 创建Anaconda虚拟环境
```bash
# 创建新的Anaconda虚拟环境（例如名为yolov8-env）
conda create -n yolov8-env python=3.8

# 激活新创建的环境
conda activate yolov8-env
```

#### 安装必要的依赖项
```bash
# 安装PyTorch（根据你的CUDA版本选择合适的命令）
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113

# 安装Ultralytics YOLOv8
pip install ultralytics

# 安装OpenCV
pip install opencv-python-headless
```

### 2. 数据准备

假设你的数据集已经按照以下结构组织：
```
datasets/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

#### 创建 `data.yaml` 文件
在 `datasets/` 目录下创建 `data.yaml` 文件，内容如下：
```yaml
train: ./images/train
val: ./images/val
test: ./images/test

nc: 20  # 类别数量
names: ['GD01', 'GS01', 'II01', 'II02', 'II03', 'IX01', 'IX02', 'IX03', 'IX04', 'IX05', 'IX06', 'IR01', 'GC01', 'IS01', 'IS02', 'IS03', 'IS04', 'ON01', 'GC07']
```

### 3. 训练模型

#### 编写训练脚本
创建一个名为 `train.py` 的文件，内容如下：
```python
from ultralytics import YOLO

# 加载预训练的YOLOv8模型
model = YOLO('yolov8s.pt')  # 可以指定更大型号如'yolov8m', 'yolov8l'等

# 开始训练
results = model.train(
    data='datasets/data.yaml',
    epochs=100,
    imgsz=1024,  # 根据图像清晰度调整
    batch=16,    # 根据显存调整
    name='powerline_inspection',
    device='cuda',  # 使用GPU
    workers=4,
    optimizer='AdamW',
    lr0=0.001,
    patience=10,
    project='runs/powerline'
)
```

### 4. 推理

#### 编写推理脚本
创建一个名为 `predict.py` 的文件，内容如下：
```python
from ultralytics import YOLO

# 加载训练好的最佳模型
model = YOLO('runs/powerline/powerline_inspection/weights/best.pt')

# 对单张图像推理
results = model.predict(
    source='path/to/test/image.jpg',
    save=True,
    conf=0.5,
    iou=0.45,
    show=False,
    project='runs/predict',
    name='powerline_test'
)

# 打印结果
for result in results:
    boxes = result.boxes  # 获取边界框
    print(f"检测到 {len(boxes)} 个目标")
```

### 5. 评估模型性能

#### 编写评估脚本
创建一个名为 `evaluate.py` 的文件，内容如下：
```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/powerline/powerline_inspection/weights/best.pt')

# 在验证集上评估
metrics = model.val(
    data='datasets/data.yaml',
    split='val',
    imgsz=1024,
    batch=16,
    conf=0.001,
    iou=0.6,
    device='cuda'
)

# 输出关键指标
print(f"mAP@0.5: {metrics.box.map:.4f}")
print(f"mAP@0.5:0.95: {metrics.box.map50_95:.4f}")
print(f"Precision: {metrics.box.p:.4f}")
print(f"Recall: {metrics.box.r:.4f}")
```

### 6. 运行脚本

确保所有脚本和数据集路径正确后，依次运行以下命令：
```bash
# 训练模型
python train.py

# 推理
python predict.py

# 评估
python evaluate.py
```

以上文字及代码仅供参考学习。
