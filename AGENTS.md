# FlyTrack V3

遵循 [V3 工作規範](AGENT_TEAM_WORKFLOW.md)。開始工作前確認分支與既有修改，僅在 `v3` 寫入。

## 研究邊界，優先於舊計畫

開始工作先讀 [專案記憶](docs/v3/MEMORY.md)。依使用者 2026-12-13 03:27（UTC+8）的指示，V3 研究問題是果蠅連接體本身是否學會追蹤、避碰與保持記憶。感測必須經由生物迴路，動作只讀指定下降神經元並作簡單映射。禁止直接感測旁路、外掛記憶、獨立控制器和部署時真值。Teacher、DAgger、PPO 只用於訓練。能調整的參數必須有生物解釋。驗收須包含神經元消融、迴路切斷與結構破壞，區分參與決策和必要性的證據。

**重萃取子圖的採用由使用者決定。** 可重建既有圖、查核原始連線與做隔離研究。未獲使用者明確決定前，維持原稿的 `v2_cx_lat`，不把任何重萃取候選用於主線訓練、驗收、封存或部署。詳見[研究紀錄](docs/v3/子圖完整性研究.md)。

**第 1 輪 R4 外掛 GRU 已撤銷主模型資格。** 禁止續訓、封存、部署或以它的結果抵充新主線驗收。保留歷史稽核材料及已凍結來源，改用新的協定、執行識別碼與獨立測試資料。此規則跨工作階段有效。

## Gazebo 正式部署驗證

開始工作時一併讀取 [V3 專案記憶](docs/v3/MEMORY.md)。**禁止在本機或本機容器執行 Gazebo 正式部署驗證。每次正式執行、續跑或重試前，必須先通知使用者，等使用者指定本次的外部主機後，才可在該主機執行。** 不得自動沿用先前主機、舊授權或改用 Colab。此規則跨工作階段有效。等待時可繼續其他已授權工作。啟動前依[重現指南](docs/v3/重現指南.md#正式批次啟動前的核對)核對兩端時鐘來源，禁止繞過批次入口直接執行正式單格。

## Colab 與 Google Drive

在專案根目錄用 `colab --auth=adc` 管理 Colab。Google Drive 由本機的 rclone 遠端 `flytrack:` 負責，沿用已保存的 OAuth 授權。跳過 `colab drivemount`。授權範圍為 `drive.file`，請用同一個 rclone 用戶端建立與讀取檔案。憑證留在本機，禁止上傳到 Colab、寫入 Git 或實驗日誌。

### 申請 GPU 前

1. 用 `colab --auth=adc sessions` 記下現有執行階段。準備好程式、資料、相依套件與獨立的執行識別碼。
2. 用 `rclone listremotes` 確認有 `flytrack:`。在 `flytrack:Drosophila_Tracking_System/v3/<run-id>/` 用 `rclone copyto` 上傳唯一命名的測試檔，下載到另一個本機路徑並比對 SHA-256，再用 `rclone deletefile` 清理該測試檔。失敗時先排查本機連線及設定，只有授權確實失效才請使用者重新授權。
3. 讀寫驗證通過後，用 `SESSION="flytrack-v3-$(date -u +%Y%m%d-%H%M%S)"` 產生名稱，確認未占用再執行 `colab --auth=adc new --session "$SESSION" --gpu T4`。核對實際 GPU 型號，記錄建立成功的名稱及負責釋放的 agent。

### 保存與續訓

訓練期間由本機定期抓回已寫完的 checkpoint，依完成步數分目錄保存。每次都核對 Colab、本機與 Drive 讀回檔案的 SHA-256，保留上一份已驗證的 checkpoint。同步設定、進度、日誌和校驗碼，便於交接。

以下在本機執行。`REMOTE_CKPT` 和 `CKPT_SHA256` 分別是 Colab 上已完成的檔案路徑和該版本的 SHA-256。`LOCAL_CKPT` 是本次下載的新檔案路徑，`RUN_ID` 和 `STEP` 對應該次訓練及存檔步數。每步成功後再進行下一步。

```bash
DRIVE_CKPT="flytrack:Drosophila_Tracking_System/v3/${RUN_ID}/${STEP}/checkpoint.pt"
colab --auth=adc download --session "$SESSION" "$REMOTE_CKPT" "$LOCAL_CKPT"
printf '%s  %s\n' "$CKPT_SHA256" "$LOCAL_CKPT" | sha256sum --check
rclone copyto "$LOCAL_CKPT" "$DRIVE_CKPT" --immutable --checksum
rclone copyto "$DRIVE_CKPT" "$LOCAL_CKPT.readback"
printf '%s  %s\n' "$CKPT_SHA256" "$LOCAL_CKPT.readback" | sha256sum --check
```

續訓時從 Drive 下載已驗證的版本，核對 SHA-256、設定、seed 與進度，再用 `colab --auth=adc upload --session "$SESSION" "$LOCAL_CKPT" "$REMOTE_CKPT"` 傳回 Colab。交接時提供執行識別碼、Drive 路徑、校驗碼與最後完成步數。

### 釋放資源

完成後確認最後一次同步。同步失敗時先取回可用的完整檔案，保留本機副本供重試，避免讓 T4 閒置等待授權。成功、失敗或取消時，只對本次確實建立且仍由自己負責的執行階段執行 `colab --auth=adc stop --session "$SESSION"`，再用 `colab --auth=adc sessions` 確認已消失。禁止使用 `--all` 或中斷其他任務。
