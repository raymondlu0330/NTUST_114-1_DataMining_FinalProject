# **TransGTR: Traffic Forecasting Project**

本專案基於 **TransGTR** 架構進行交通流量預測，並包含針對 Loss Function、模型架構 (TCN) 以及新資料集 (M05A) 的實驗與改動。

**Reference**: Base code adapted from the original [TransGTR Repository](https://www.google.com/search?q=https://github.com/Lehyu/TransGTR).

## **1\. 檔案結構說明 (Project Structure)**

本專案主要檔案功能說明如下：

* **model.py**：實作基礎模型，包含節點特徵網路 (DistilTSFormer)、圖生成器 (DiscreteGraphLearningV2) 以及預測模型。  
* **engine.py**：實作 TransGTR 的訓練器 (Trainer) 邏輯。  
* **util.py**：包含必要的工具函數，如評估指標 (Metrics) 與資料集讀取。  
* **train\_tsformer.py**：訓練來源域特徵提取網路的腳本。  
* **train\_distil.py**：透過知識蒸餾 (Knowledge Distillation) 訓練節點特徵網路 $\\theta\_{nf}$。  
* **train\_forecast.py**：聯合訓練預測模型 $\\theta$ 與圖生成器 $\\phi$ (Joint Training)。

## **2\. 環境設定 (Environment Setup)**

### **建議環境**

* **Python**: 3.8+ (Original tested on 3.8.5)  
* **PyTorch**: 1.9.0+

### **安裝依賴套件**

請執行以下指令安裝所需套件：

pip install \-r requirements.txt

*(註：若無 requirements.txt，本專案主要依賴 PyTorch, NumPy, Pandas, SciPy, Matplotlib, h5py)*

## **3\. 資料集準備 (Data Preparation)**

由於 GitHub 檔案大小限制，資料集託管於 Google Drive。

注意：資料包內的數據皆已完成前處理 (Pre-processed)，解壓縮後即可直接進行訓練與預測。  
(原始前處理腳本位於 data\_scripts/，但在本作業流程中可忽略)

1. **下載資料**：  
   * 請點擊此連結下載 data.zip： [**Google Drive Link**](https://drive.google.com/file/d/1M6aByrubPosQer06Lv0xY5ROS0H3EQfI/view?usp=sharing)  
2. **解壓縮**：  
   * 將 data.zip 解壓縮至本專案的根目錄。  
   * 確認解壓縮後的目錄結構如下：

TransGTR/  
├── data/  
│   ├── METR-LA/   (內含已處理好的 .pkl, .h5 等檔案)  
│   ├── PEMSD7M/  
│   ├── M05A/      (台灣交通數據集)  
│   └── PEMS-BAY/  
├── data_scripts
├── experiments\_results/  
├── engine.py
├── ...

## **4\. 實驗執行步驟 (Execution Steps)**

本專案包含三個主要部分的實驗。請依照以下順序執行。

### **Part A: 標準流程 (METR-LA \-\> PEMSD7M)**

此部分重現從 METR-LA 遷移至 PEMSD7M 的結果。

Step 1: Train Source Feature Network (METR-LA)  
訓練來源域特徵提取網絡 (TSFormer)。  
(若使用預訓練權重可跳過，或執行以下指令)  
python train\_tsformer.py \--data data/METR-LA \--model TSFormer

Step 2: Distillation (METR-LA \-\> PEMSD7M)  
執行知識蒸餾，訓練 Node Feature Network $\\theta\_{nf}$：  
python train\_distil.py \\  
    \--sdata data/METR-LA \\  
    \--tdata data/PEMSD7M \\  
    \--teacher\_model\_path garage\_tsformer/METR-LA/test/best\_pretrained\_test\_3.5537.pth \\  
    \--data\_number 7 \\  
    \--student\_model DistilFormer \\  
    \--expid PEMSD7M\_Distil

Step 3: Forecasting (PEMSD7M)  
在目標域進行預測，聯合訓練 Forecasting Model $\\theta$ 與 Graph Generator $\\phi$：  
python train\_forecast.py \\  
    \--sdata data/METR-LA \\  
    \--tdata data/PEMSD7M \\  
    \--tsformer\_path garage\_nf/PEMSD7M/METR-LA\_PEMSD7M\_Distil/epoch\_best.pth \\  
    \--model DistilFormer \\  
    \--expid PEMSD7M\_Forecast

### **Part B: 專案改動與實驗 (Modifications)**

#### **改動一：Loss Function 修改 (Loss Modification)**

* **說明**：針對 Loss Function 的程式碼修改實驗已完成。為保持程式碼整潔，相關改動目前已被註解 (Commented out)。  
* **結果**：請直接參閱 experiments\_results/ 資料夾，內含使用修改後 Loss 的訓練 Loss 收斂圖與相關數據圖表。

#### **改動二：更換 Student Model 為 TCN**

* **說明**：將原有的 Student Model 架構替換為 Temporal Convolutional Network (TCN) 進行蒸餾與預測。  
* **執行指令**：

python3 train\_distil.py \\  
    \--sdata data/METR-LA \\  
    \--tdata data/PEMSD7M \\  
    \--teacher\_model\_path garage\_tsformer/METR-LA/test/best\_pretrained\_test\_3.5537.pth \\  
    \--student\_model TCN \\  
    \--data\_number 7 \\  
    \--batch\_size 4 \\  
    \--short\_his 336 \\  
    \--num\_epoch 10 \\  
    \--expid METRLA\_to\_PEMSD7M\_TCNKD \\  
    \--device cuda:1

#### **改動三：引入台灣資料集 M05A (New Dataset: M05A)**

* **說明**：將 Target Dataset 更換為台灣 M05A 資料集，測試模型在不同場域的遷移能力。  
* 資料生成流程紀錄 (Data Generation Log)：  
  (註：此部分僅供參考，data.zip 中已包含生成後的檔案，無需重複執行)  
  \# 1\. 產生原始速度矩陣  
  python data\_scripts/build\_M05A\_raw.py

  \# 2\. 產生距離矩陣（SE）  
  python data\_scripts/build\_M05A\_real\_adj.py

  \# 3\. 產生 KNN adjacency  
  python data\_scripts/build\_M05A\_KNN\_adj.py

  \# 4\. 產生 TransGTR 標準格式（訓練用與預測用）  
  python data\_scripts/generate\_training\_data\_M05A.py \--history\_seq\_len 2016 \--future\_seq\_len 12  
  python data\_scripts/generate\_training\_data\_M05A.py \--history\_seq\_len 12   \--future\_seq\_len 12

* **執行流程 (Execution for M05A)**：  
  1. **Source Training**: 使用 Part A 的 Step 1 訓練好的 METR-LA 模型 (無需重跑)。  
  2. Distillation (METR-LA \-\> M05A)：  
     執行知識蒸餾，將知識從 METR-LA 遷移至 M05A：  
     python train\_distil.py \\  
         \--device cuda:1 \\  
         \--sdata data/METR-LA \\  
         \--tdata data/M05A \\  
         \--teacher\_model\_path garage\_tsformer/METR-LA/test/best\_pretrained\_test\_3.5537.pth \\  
         \--data\_number 7 \\  
         \--student\_model DistilFormer \\  
         \--batch\_size 4 \\  
         \--num\_epoch 10 \\  
         \--expid MO5A\_DistilFormer\_from\_METRLA

  3. Final Forecasting (pure TSFormer on M05A)：  
     使用蒸餾後的特徵網路進行最終預測：  
     python train\_forecast\_pure\_tsformer.py \\  
         \--device cuda:1 \\  
         \--data\_path data/M05A \\  
         \--tsformer\_path garage\_nf/M05A/METR-LA\_M05A\_DistilFormer\_from\_METRLA/epoch\_10\_4.6794.pth \\  
         \--model DistilFormer \\  
         \--batch\_size 1 \\  
         \--embed\_dim 96 \\  
         \--freeze\_backbone \\  
         \--history\_seq\_len 12 \\  
         \--future\_seq\_len 12 \\  
         \--expid pure\_tsformer\_M05A

## **5\. 實驗結果 (Results)**

所有的訓練 Log、預測視覺化結果與 Loss 曲線圖皆儲存於 experiments\_results/ 資料夾中，可直接查看以驗證改動成效。