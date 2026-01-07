import os
import shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# ==========================================
# 🛠️ 1. 設定路徑 (請確認這些路徑正確)
# ==========================================
# 標準答案 (Ground Truth)
GT_LABELS_DIR = Path(r"C:\Users\User\Desktop\ML1141\datasets\val\labels")
# 預測結果 (Prediction) - 使用我們剛剛重新跑出來的 val_final
PRED_LABELS_DIR = Path(r"C:\Users\User\Desktop\ML1141\runs\detect\val_final\labels")
# 圖片原始檔
IMAGES_DIR = Path(r"C:\Users\User\Desktop\ML1141\datasets\val\images")
# 輸出結果資料夾
OUTPUT_DIR = Path("analysis_output")

# IoU 門檻值 (大於這個值才算對)
IOU_THRESHOLD = 0.5

# ==========================================
# 🛠️ 2. 核心功能函數
# ==========================================

def get_boxes(file_path):
    """讀取 txt 檔案中的座標框"""
    boxes = []
    if not file_path.exists():
        return boxes
    with open(file_path, "r") as f:
        for line in f:
            parts = list(map(float, line.strip().split()))
            if len(parts) >= 5:
                # 格式: [class, x_center, y_center, width, height]
                boxes.append(parts)
    return boxes

def calculate_iou(box1, box2):
    """計算 IoU (交集/聯集)"""
    b1_x1, b1_y1 = box1[1] - box1[3]/2, box1[2] - box1[4]/2
    b1_x2, b1_y2 = box1[1] + box1[3]/2, box1[2] + box1[4]/2
    b2_x1, b2_y1 = box2[1] - box2[3]/2, box2[2] - box2[4]/2
    b2_x2, b2_y2 = box2[1] + box2[3]/2, box2[2] + box2[4]/2

    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)

    if inter_x2 < inter_x1 or inter_y2 < inter_y1: return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    return inter_area / (b1_area + b2_area - inter_area + 1e-6)

def draw_and_save(img_path, gt_boxes, pred_boxes, save_path):
    """畫圖並儲存：綠色=標準答案, 紅色=預測結果"""
    if not img_path.exists(): return
    try:
        img = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        w, h = img.size

        # 畫 GT (綠色)
        for box in gt_boxes:
            x, y, bw, bh = box[1], box[2], box[3], box[4]
            x1, y1 = (x - bw/2)*w, (y - bh/2)*h
            x2, y2 = (x + bw/2)*w, (y + bh/2)*h
            draw.rectangle([x1, y1, x2, y2], outline="#00FF00", width=3) # 綠色

        # 畫 Pred (紅色)
        for box in pred_boxes:
            x, y, bw, bh = box[1], box[2], box[3], box[4]
            x1, y1 = (x - bw/2)*w, (y - bh/2)*h
            x2, y2 = (x + bw/2)*w, (y + bh/2)*h
            draw.rectangle([x1, y1, x2, y2], outline="#FF0000", width=3) # 紅色
        
        img.save(save_path)
    except Exception as e:
        print(f"畫圖失敗: {e}")

# ==========================================
# 🛠️ 3. 主程式邏輯
# ==========================================
def evaluate():
    print("🚀 開始執行 Vibe Coding 模型驗證分析...")
    
    # 建立分類資料夾
    dirs = {
        "TP": OUTPUT_DIR / "visualizations" / "True_Positive",  # 抓對了
        "FP": OUTPUT_DIR / "visualizations" / "False_Positive", # 抓錯了 (誤報)
        "FN": OUTPUT_DIR / "visualizations" / "False_Negative", # 沒抓到 (漏報)
        "ALL": OUTPUT_DIR / "visualizations" / "All_Images"
    }
    
    # 這裡使用 ignore_errors=True 來避免 WinError 5 檔案被鎖住的問題
    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
        
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    gt_files = list(GT_LABELS_DIR.glob("*.txt"))
    
    stats = {"TP": [], "FP": [], "FN": []}
    
    print(f"📂 正在分析 {len(gt_files)} 張圖片...")

    for gt_file in gt_files:
        file_id = gt_file.stem
        pred_file = PRED_LABELS_DIR / f"{file_id}.txt"
        img_file = IMAGES_DIR / f"{file_id}.png"

        gt_boxes = get_boxes(gt_file)
        pred_boxes = get_boxes(pred_file)
        
        # 判斷狀態
        status = "Unknown"
        max_iou = 0.0
        
        # 邏輯判斷 (簡化版：針對單一物件)
        if len(gt_boxes) > 0 and len(pred_boxes) > 0:
            # 兩邊都有框，檢查重疊率
            for p in pred_boxes:
                for g in gt_boxes:
                    iou = calculate_iou(g, p)
                    if iou > max_iou: max_iou = iou
            
            if max_iou >= IOU_THRESHOLD:
                status = "TP" # 成功
            else:
                status = "FP" # 位置不對
                
        elif len(gt_boxes) > 0 and len(pred_boxes) == 0:
            status = "FN" # 漏抓 (有答案但沒預測)
        elif len(gt_boxes) == 0 and len(pred_boxes) > 0:
            status = "FP" # 誤抓 (沒答案但有預測)
        else:
            continue # 兩邊都沒有 (背景)，跳過

        # 紀錄
        if status in stats:
            stats[status].append(file_id)
            
        # 畫圖並分類存檔
        save_name = f"{file_id}_{status}.jpg"
        draw_and_save(img_file, gt_boxes, pred_boxes, dirs[status] / save_name)
        draw_and_save(img_file, gt_boxes, pred_boxes, dirs["ALL"] / save_name)

    # ==========================================
    # 📝 4. 產生 Markdown 報告 (完全對照投影片格式)
    # ==========================================
    report_path = OUTPUT_DIR / "report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# YOLO 評估摘要\n\n")
        f.write(f"- **IoU 閾值**: {IOU_THRESHOLD}\n")
        f.write(f"- **總影像數量**: {len(gt_files)}\n")
        f.write(f"- **True Positive (TP) 數量**: {len(stats['TP'])}\n")
        f.write(f"- **False Positive (FP) 數量**: {len(stats['FP'])}\n")
        f.write(f"- **False Negative (FN) 數量**: {len(stats['FN'])}\n\n")
        
        f.write("## 📂 圖檔分類檢視\n")
        f.write(f"- 含 FP 的圖片: {', '.join(stats['FP'][:10])} ...等共 {len(stats['FP'])} 張\n")
        f.write(f"- 含 FN 的圖片: {', '.join(stats['FN'][:10])} ...等共 {len(stats['FN'])} 張\n")
        f.write(f"- 僅有 TP 的圖片: {', '.join(stats['TP'][:10])} ...等共 {len(stats['TP'])} 張\n\n")
        
        f.write("## 🖼️ 圖像輸出分類路徑\n")
        f.write(f"- 全部影像: `analysis_output/visualizations/All_Images`\n")
        f.write(f"- False Positive (誤報): `analysis_output/visualizations/False_Positive`\n")
        f.write(f"- False Negative (漏報): `analysis_output/visualizations/False_Negative`\n")
        f.write(f"- True Positive (正確): `analysis_output/visualizations/True_Positive`\n")

    print("-" * 30)
    print("✅ 分析完成！請打開 analysis_output 資料夾查看結果。")
    print(f"📄 報告位置: {report_path}")

if __name__ == "__main__":
    evaluate()