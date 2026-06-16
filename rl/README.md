# Face Recognition System

基于 PyTorch 的端到端人脸识别系统，使用 **MTCNN** 进行人脸检测，**FaceNet (InceptionResnetV1)** 进行特征提取与身份匹配。

## 架构

```
┌──────────┐     ┌──────────────┐     ┌──────────────┐
│  图像/视频  │ ──► │  FaceDetector  │ ──► │ FaceRecognizer │
└──────────┘     │   (MTCNN)     │     │   (FaceNet)   │
                 └──────────────┘     └──────┬───────┘
                                             │
                                      ┌──────▼───────┐
                                      │ FaceDatabase  │
                                      │   (匹配/存储)  │
                                      └──────────────┘
```

| 模块 | 文件 | 功能 |
|------|------|------|
| `FaceDetector` | `face_recognition/detector.py` | MTCNN 人脸检测 + 5点对齐 |
| `FaceRecognizer` | `face_recognition/recognizer.py` | FaceNet 512维嵌入 + 余弦相似度匹配 |
| `FaceDatabase` | `face_recognition/database.py` | 已知人脸库管理 + JSON 持久化 |
| `FaceRecognitionPipeline` | `face_recognition/pipeline.py` | 完整流水线 + 标注可视化 |

## 安装

```bash
pip install -r requirements.txt
```

首次运行时会自动下载 MTCNN 和 InceptionResnetV1 的预训练权重（约 100 MB）。

## 使用方法

### 1. 注册已知人脸

将每个人的面部照片放入以姓名命名的子目录：

```
known_people/
  alice/
    photo1.jpg
    photo2.jpg
  bob/
    photo.jpg
```

```bash
python main.py register --db faces.json --source ./known_people/
```

### 2. 识别单张图片中的人脸

```bash
python main.py identify --db faces.json --image test.jpg --output annotated.jpg
```

可选输出 JSON 结果：

```bash
python main.py identify --db faces.json --image test.jpg --json result.json
```

### 3. 实时摄像头识别

```bash
python main.py live --db faces.json
```

也可以对视频文件进行识别：

```bash
python main.py live --db faces.json --source video.mp4
```

### 4. 仅提取特征向量

```bash
python main.py features --image test.jpg --output embeddings.json
```

### 5. 快速演示

```bash
python demo.py
```

## Python API

```python
import cv2
from face_recognition import (
    FaceDatabase, FaceDetector, FaceRecognizer, FaceRecognitionPipeline
)

# 初始化
detector = FaceDetector(device="cuda")       # 或 "cpu" / "mps"
recognizer = FaceRecognizer(threshold=0.6)
database = FaceDatabase("faces.json")

# 完整流水线
pipeline = FaceRecognitionPipeline(database=database, device="cuda")

# 处理单张图片
image = cv2.imread("photo.jpg")
result = pipeline.process_image(image)

for face in result.faces:
    print(f"  {face.identity or 'Unknown'}: {face.confidence:.3f}")

# 提取特征向量（不匹配）
features = pipeline.extract_features(image)
# {"face_0": ndarray(512,), "face_1": ndarray(512,)}
```

## 后处理功能

| 功能 | 方法 | 说明 |
|------|------|------|
| 身份判断 | `pipeline.identify_known(embedding)` | 判断单个嵌入是否属于已知人员 |
| 特征提取 | `pipeline.extract_features(image)` | 提取所有人脸的 512 维特征向量 |
| 多参考匹配 | `recognizer.match_against_all(emb, db)` | 每个身份支持多张参考照片 |
| 结果标注 | `pipeline.annotate_frame(frame, result)` | 在原图上绘制边界框和身份标签 |

## 参数调优

- **`--threshold`**：匹配阈值（默认 0.6）。越高越严格（更少误报），越低越宽松（更少漏检）。
- **`--device`**：`cpu` / `cuda` / `mps`。默认自动检测。
- **`--skip N`**（live 模式）：每 N 帧处理一次，降低 CPU/GPU 占用。
- **`--resize WxH`**（live 模式）：缩小分辨率加速推理。

## 依赖

- `torch` / `torchvision` — 深度学习框架
- `facenet-pytorch` — MTCNN + InceptionResnetV1 预训练模型
- `opencv-python` — 图像/视频 I/O 与可视化
- `numpy` / `scipy` — 数值计算
- `Pillow` — 图像格式处理
