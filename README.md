# Member B 初版项目：Keyframe Extraction + OCR

该项目用于完成视觉解析阶段的最小可交付：

- 从视频提取关键帧
- 对关键帧执行 OCR
- 生成“帧 + 时间戳 + OCR 文本”的对应结果
- 输出阶段能力边界说明（哪些 slide / board / screen text 提取效果好）

## 1. 环境准备

### Python 依赖

```bash
pip install -r requirements.txt
```

### 系统依赖（Tesseract）

本项目使用 `pytesseract`，需要系统安装 Tesseract OCR 引擎。

Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr tesseract-ocr-chi-sim
```

## 2. 运行方式

运行时会显示关键帧提取进度条（已处理帧数与已保存关键帧数）。

```bash
python -m src.run_pipeline \
  --video /path/to/your/video.mp4 \
  --output-dir outputs \
  --sample-every-sec 2.0 \
  --scene-threshold 0.1 \
  --ocr-lang eng+chi_sim
```

## 3. 输出文件

运行后会生成：

- `outputs/keyframes/`：提取出的关键帧图片
- `outputs/frame_ocr_mapping.csv`：结构化结果（帧、时间戳、OCR 文本）
- `outputs/frame_ocr_mapping.json`：同内容 JSON 版本

## 4. 样例交付

示例文件位于：

- `examples/sample_frame_ocr_mapping.csv`
- `examples/sample_frame_ocr_mapping.json`
- `docs/extraction_capability.md`

## 5. 参数建议

- `--sample-every-sec`
  - 值越小：关键帧更密集，计算更慢
  - 值越大：关键帧更稀疏，可能漏掉瞬时变化
- `--scene-threshold`
  - 值越小：更容易判定为场景变化
  - 值越大：只保留变化明显的帧

建议先从 `2.0 + 0.35` 开始，再按视频内容调参。
