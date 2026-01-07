# Aortic Valve Detection using YOLO

本專案使用 YOLO 模型針對主動脈瓣膜影像進行自動化偵測。

## 環境配置 (Environment Setup)

請確保您的執行環境已安裝 Python 3.10+ 與 CUDA 支援的 GPU。

1. **建立虛擬環境 (Optional)**
   ```bash
   conda create -n ml_yolo python=3.10
   conda activate ml_yolo
   ```

2. **安裝依賴套件**
   請安裝 PyTorch 與 Ultralytics：
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   pip install ultralytics opencv-python pillow pandas matplotlib
   ```

## 資料準備 (Data Preparation)

1. 將 `training_image.zip` 與 `training_label.zip` 放入專案根目錄。
2. 執行 `train .ipynb` 中的資料處理區塊。
3. 程式會自動將資料解壓縮並依照病患編號 (Patient ID) 切分為：
   - **Train**: Patient 01-40
   - **Val**: Patient 41-45
   - **Test**: Patient 46-50

## 訓練流程 (Training)

使用 `train .ipynb` 進行訓練，主要參數如下：
- 模型：YOLOv12n (`yolo12n.pt`)
- Epochs：10
- Batch Size：16
- Image Size：640

訓練完成後，權重將儲存於 `runs/detect/train/weights/best.pt`。

## 模型評估 (Evaluation)

本專案提供客製化的評估腳本 `eval_yolo.py`，可計算 IoU 並繪製預測結果。

**執行方式：**
```bash
python eval_yolo.py
```

**輸出結果：**
- **統計報告**：`analysis_output/report.md` (包含 TP/FP/FN 統計)
- **視覺化結果**：`analysis_output/visualizations/` (包含綠色框 Ground Truth 與紅色框 Prediction 的對比圖)

## 重要檔案說明
- `train .ipynb`: 主要訓練與資料處理筆記本。
- `eval_yolo.py`: 獨立的模型評估程式。
- `aortic_valve_colab.yaml`: YOLO 資料集設定檔。
