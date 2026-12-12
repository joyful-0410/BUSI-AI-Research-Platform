# 研究方法

## 資料集與資料切分
BUSI 原始影像共 780 張：Benign 437、Malignant 210、Normal 133。資料稽核發現一組跨類別 SHA256 完全相同的重複影像，因此兩張均排除。資料切分版本 v2：訓練集 481、驗證集 104、獨立測試集 104、探索性偽影分析保留集 89；另排除 2 張重複影像。

沒有可靠的病人層級識別碼，因此不能聲稱採用病人層級切分，也無法完全排除同一病人影像跨集合的可能性。

## 模型訓練
- 架構：ImageNet-pretrained ResNet18，最後全連接層改為三類輸出。
- 類別順序：benign=0、malignant=1、normal=2。
- 輸入尺寸：224 × 224。
- 最多訓練 30 epochs；batch size 16。
- Optimizer：AdamW；learning rate 1e-4；weight decay 1e-4。
- 損失函數：依訓練集類別數計算 class-weighted CrossEntropy。
- 最佳模型：依驗證集 Macro F1 選取，最佳 epoch 19。
- 獨立測試集只用於最終評估，未用於選模。

## Grad-CAM 與 lesion mask
以 ResNet18 layer4 最後區塊卷積層產生 Grad-CAM。每張 CAM 經 ReLU 與單張影像內 min-max 正規化。取 CAM 最高 20% 像素，與 BUSI lesion mask 計算 Dice 與 lesion recall；另計算 lesion mask 內 CAM 值總和占全圖 CAM 值總和比例。

BUSI mask 是病灶遮罩，不是文字、卡尺或其他偽影遮罩。每張影像的 CAM 經各自正規化，因此不可將不同影像的絕對 CAM 強度直接比較。

## 偽影標註與文字遮蔽
89 張探索性保留影像由單一標註者人工檢視文字、卡尺、Doppler 與其他標記。此樣本不是代表性抽樣，標註未經第二位專家獨立確認。

文字遮蔽先導實驗以高特異度 OCR 詞彙篩出 7 張候選影像，遮蔽文字區域後比較真實類別機率，並以配對隨機區域遮蔽作為控制。樣本數極小，只能作為先導探索。
