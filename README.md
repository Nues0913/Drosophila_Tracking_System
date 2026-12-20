# 果蠅連接體多感官追蹤系統（FlyTrack）

FlyTrack 研究果蠅神經迴路能否在看不見目標時，整合氣味與風向，調整速度和方向。V3 主模型沿用 MaleCNS v1.0 原圖 A 的 8,792 個神經元與 185,261 條有向邊。視覺前端使用 flyvis，動作只讀指定的十個下降神經元。部署演員不能取得目標真實座標，也不能外接記憶網路。

**[V3 研究歸檔](https://github.com/Nues0913/Drosophila_Tracking_System/releases/tag/v3.0.0-research)** · [實驗導覽](docs/v3/status.md) · [完整結果](docs/v3/固定配方結果.md) · [下載互動圖表](https://github.com/Nues0913/Drosophila_Tracking_System/releases/download/v3.0.0-research/validation.html) · [重現指南](docs/v3/重現指南.md)

## V3 連接體研究已結案

**兩個世界都少碰撞，只有 Puff 的遮蔽成功回合增加。** 下表把雙模態基座 VO2 與訓練後的 VO3 放在相同場景比較。每個世界有 1,000 對回合，來自 5 個訓練種子、2 種運動，各 100 回。碰到目標或牆立即判失敗。

| 遮蔽世界 | 成功回合 VO2 → VO3 | 碰撞 | 超距失敗 | 其他失跟 |
| --- | ---: | ---: | ---: | ---: |
| Wind 風場 | 196 → 170 | 415 → 247 | 311 → 520 | 78 → 63 |
| Puff 煙羽 | 339 → 391 | 393 → 205 | 204 → 332 | 64 → 72 |

Wind 原先碰撞的 415 回中，72 回轉為成功，126 回轉為超距失敗。減碰與成功的聯合門檻未過。換成純視覺策略作對照，VO3 在 Wind 遮蔽時多成功 125 回，支持多感官有助追蹤。神經干預與等預算重訓仍不足以證明原拓樸具有必要性。

五個種子均未通過開發六關，雲端工程驗收也未通過。**V3 模型僅供研究，沒有部署資格。** 本文的 V3 指研究版本，在原始表格的 `variant` 欄中，`V3` 專指純視覺對照，`VO3` 才是雙模態主模型。

### 從資料驗證結論

只需 Python 3.11 以上的標準函式庫，無須下載模型。已有 `v3` 工作副本時，直接在儲存庫根目錄執行最後一行。

```bash
git clone --single-branch --branch v3 -c core.autocrlf=false https://github.com/Nues0913/Drosophila_Tracking_System.git flytrack-v3
cd flytrack-v3
python3 -IBu scripts/v3/check_results.py
```

| 想確認的問題 | 證據與入口 |
| --- | --- |
| 哪些回合由碰撞變成成功或超距 | [配對轉移表](docs/v3/固定配方統計/transitions.csv) · [逐種子比較](docs/v3/固定配方結果.md#wind-遮蔽) |
| 如何分辨感測增益與訓練效益 | [預先登記的比較](docs/v3/固定配方驗證.md) · [21 項檢定](docs/v3/固定配方統計/tests.csv) · [判定](docs/v3/固定配方統計/decisions.json) |
| 迴路是否參與決策 | [主模型](python/flytrack_v3/circuit.py) · [因果干預](python/flytrack_v3/lesions.py) · [結果限制](docs/v3/固定配方結果.md#神經干預與結構驗證) |
| 如何重算 186,000 回、核對 40 份策略 | [查核包與離線驗證](docs/v3/archive/README.md) · [25 份完整訓練終點](docs/v3/archive/release-endpoints.csv) |
| 哪些模型或舊結果不能沿用 | [第一輪撤回](docs/v3/撤回紀錄.md) · [隔離子圖 B](docs/v3/機制診斷.md) · [研究邊界](docs/v3/MEMORY.md) |

統計推論的配對單位是訓練種子。第 1 種子參與選型，報告另列第 2–5 種子的敏感度分析。離線重算使用已保存的評測資料，無須 GPU、ROS 或 Gazebo。資料來源、轉換及第三方授權見[來源聲明](docs/v3/archive/NOTICE.md)。

## 已交付版本

**目前正式版為 [formal-v2](https://github.com/Nues0913/Drosophila_Tracking_System/releases/tag/formal-v2)。** A3 第十五版的正式矩陣有六個變體、五個訓練 seed。G-A、G-D、G-E 通過，G-B、G-C 未通過。VO2 在曲線正常情境的成功率為 `v1compat` 100.0%、`wind` 98.8%。結果、限制及重現方式見 [v2 報告](docs/v2/report.md)、[V2 封存狀態](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/v2/status.md)、[訓練手冊](docs/v2/train.md)及[凍結協定](configs/v2/evaluation_protocol.yaml)。

**formal-v1 已交付。** 2D 與 Gazebo 的已登記比較均未支持 VO、VO-late 對 V 的遮蔽優越性，G3 的 normal 成功率門檻也未達成。完整數據、事後研究與展示紀錄見 [formal-v1 報告](docs/formal_v1_report.md)和 [v1 進度紀錄](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/status.md)。

## V1 歷史重現說明

<details>
<summary>展開 V1 安裝、資料準備、訓練及 ROS 部署說明</summary>

本節描述 V1 的架構與歷史執行環境。下列命令使用此分支保留的 V1 工具，含正式交付後追加的比較設定。當年的版本見 [formal-v1 標籤](https://github.com/Nues0913/Drosophila_Tracking_System/tree/formal-v1)。V2 和 V3 各有獨立的模型、協定與重現指南。

### 0. 需求

- Linux x86_64：原生 Ubuntu，或 Windows 上的 WSL2。Colab 也可以，見 [docs/gpu_hosts.md](docs/gpu_hosts.md)。
- NVIDIA GPU，驅動支援 CUDA 12.6。GTX 1050 3 GB 在 PPO 更新時會 OOM，建議 8 GB 以上（未實測下限）。
- 約 5 GB 磁碟空間；只有重新萃取子圖時才需要額外 1.2 GB 原始資料。

### 1. 取得程式與環境

```bash
git clone --branch v3 https://github.com/Nues0913/Drosophila_Tracking_System.git flytrack
cd flytrack
curl -LsSf https://astral.sh/uv/install.sh | sh     # 已安裝 uv 可略過
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --require-hashes -r requirements/ml-cu126-py312.lock
uv pip install --python .venv/bin/python --no-deps -e .
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

lock 檔固定 Linux x86_64、Python 3.12、PyTorch 2.9.1+cu126（細節見 [requirements/README.md](requirements/README.md)）。

### 2. 已隨 repo 附上的產物

不需要重新下載原始資料或轉換前端就能開始訓練：

| 路徑 | 內容 |
| --- | --- |
| `data/subgraphs/olfactory_v2_nokc/` | 正式 no-KC 子圖（4502 神經元、31682 邊）、來源 manifest 與盤點報表 |
| `data/subgraphs/main/` | 歷史子圖（2569 神經元、14165 邊），保留供舊證據使用 |
| `artifacts/frontend/` | 轉換後的 flyvis 前端 `frontend.npz` 與 parity 驗證 |
| `artifacts/data_execution/*.json` | 候選型別掃描、原始 schema、子圖獨立驗證結果 |

### 3. 確認環境正常

```bash
pytest python/tests                    # 全部應通過（自動使用 artifacts/frontend）
ruff check python scripts
python -m flytrack_train audit-env --config configs/train/evaluate.yaml      # teacher 須成功、盲目策略須失敗
python -m flytrack_train ppo --config configs/train/smoke.yaml --device cuda   # 約 10 秒的小流程
```

### 4. 重現 formal-v1 訓練

正式啟動以 #28 的 PM Decision 與共同 main SHA 為準。#77 已修正有效預算：有效 VO 為 14,546，GRU hidden=16 加 bottleneck=18 的 effective 為 14,904（相對 VO +2.46%），六個變體都在 ±5% 內，不能把零學習率參數當成可更新參數。修正內容已由 PR #79 合併（main `35432c3`）；下列是正式矩陣的執行方式。

```bash
python scripts/prepare_experiments.py --device cuda --jobs 2
cat runs/experiment_configs/parameter_budget.json      # 六變體 BC effective（lr>0）須在有效 VO 的 ±5% 內（#77）
bash runs/experiment_configs/run_all.sh                # 6 變體 × 5 種子，每個為 pretrain → BC/DAgger
python -m flytrack_train evaluate --config configs/train/evaluate.yaml --device cuda
python -m flytrack_train evaluate --config configs/train/evaluate_wander.yaml --device cuda   # 次要 wander，另列
python -m flytrack_train evaluate --config configs/train/evaluate_registered.yaml --device cpu  # 補上 VO-late 的已登記比較，不重跑模擬
```

正式訓練鏈到 BC/DAgger 為止，最終 actor 是 `runs/bc/{variant}/seed_{seed}/actor`。PPO 依 [#35](https://github.com/Nues0913/Drosophila_Tracking_System/issues/35) 的 Decision 移出正式鏈，保留為研究項目；`--algorithm ppo` 或 `es` 可以在 BC 之後加一個階段，但這種結果不屬於正式矩陣。

`run_all.sh` 呼叫 `scripts/run_experiments.py`，開始前先審計 BC（以及有加 RL 階段時的 PPO／ES）的世界（固定動作策略成功率須 ≤10%）。正式 BC 後的 G4 與 DN 失敗分類見下段。工具預設同時跑 3 組，正式分工則固定傳入 `--jobs 2`；每組內階段依序執行，中斷後會驗證既有產物與 gate，再決定略過或續跑。額外參數會傳下去，例如 `bash runs/experiment_configs/run_all.sh --seeds 2` 或 `--variants VO --seeds 0 --jobs 1`。環境模擬在 CPU 子行程平行執行（`--workers`，預設依 CPU 數分配），預訓練資料同一種子只收集一次（`runs/datasets/`）。

O／VO／VO-late 在 BC 後要求氣味左右交換的平均 |Δω| ≥1e−3 rad/s 且至少是同 chain odor-pretrain 起點的 3 倍；V／GRU／RS 只記錄模態診斷。終端 BC 的轉向品質失敗保留數值並繼續評估，工程失敗則讓整個矩陣在階段交界停止，`--keep-going` 也不能略過。完整規則與揭露要求見 [協定凍結依據](docs/protocol_freeze_2026-10-28.md)。

WSL2 預設只分到主機約一半記憶體；16 GB 筆電建議在 Windows 的 `%USERPROFILE%\.wslconfig` 寫入 `[wsl2]`、`memory=12GB`，再於 PowerShell 執行 `wsl --shutdown` 後重開 Ubuntu。筆電訓練時請插電並使用最佳效能電源模式。

先跑單一變體、單一種子確認穩定性與速度。V1 原始主機安排見[歷史紀錄](docs/gpu_hosts.md#分工跑正式訓練)。V3 的資源調度與產物保存方式見[工作規範](AGENT_TEAM_WORKFLOW.md)。

## 已確認的實作決策

- 主模態為視覺＋嗅覺；溫度感覺留待主模型完成後再評估。
- 早期視覺採方案 A，所有模型共用同一份凍結前端與固定 ORN 轉換。沒有真正的 flyvis 前端產物時，模型建立、訓練與部署會報錯。
- V／O 使用相同完整中央圖與相同參數數，只關閉另一模態輸入。VO-late 使用分離的遞迴狀態、模態子圖和晚期 DN 讀出，型別參數共享。
- GRU 與 RS 比較中央網路結構；研究結論限定在共同感測前端之後的比較。RS 保持入出度、密度和號誌比例，保留原邊的參數共享標籤。
- actor 只接收 `vision`、`odor`、`valid`；教師、critic、獎勵與評估可以讀真值，真值不進入 actor。
- 中央遞迴初始化把 |W| 的譜半徑壓到 `init_spectral_radius`（0.9），否則真實突觸數會讓 ReLU 動態發散；接進運動 DN 的邊另有固定增益 `motor_input_gain`（100），避免方位訊號到 DN 時被一起壓小（見 [MODEL_NOTES](python/flytrack_core/model/MODEL_NOTES.md)）。
- 每回合隨機化目標繞圈方向、半徑與起始位置（2D 與 Gazebo 共用），成功須在 2 m 內**且**朝向目標 45° 內；訓練與正式評估前以 `audit-env` 確認固定動作策略無法成功（見 [SIM_NOTES](python/flytrack_sim/SIM_NOTES.md)）。
- Gazebo 先評估直接移轉的 2D 模型；追加微調另立實驗。
- 核心只依賴 NumPy／PyTorch，ROS 與 Gymnasium 是外層，模組按責任拆分（見下方「目錄與責任」）。

## 目錄與責任

```text
configs/                         感測契約、萃取、模型、訓練與情境設定
python/connectome_extract/       官方表格下載、inventory、路徑式子圖萃取
python/flytrack_core/            契約、神經模型、感測、羽流、軌跡與評估計算
python/flytrack_sim/             2D Gymnasium 環境與特權教師
python/flytrack_train/           預訓練、BC／DAgger、PPO、ES、評估及匯出
python/tests/                    pytest
ros2_ws/src/flytrack_interfaces/ ROS 自訂訊息
ros2_ws/src/flytrack_policy/     感測訂閱、模型推論、看門狗及控制命令
ros2_ws/src/flytrack_world/      氣味、目標、情境、干擾和回合重置
ros2_ws/src/flytrack_eval/       唯讀評估、rosbag 與真值隔離測試
ros2_ws/src/flytrack_bringup/    launch、bridge、差速機器人與場地
docker/                          ML／ROS 兩個映像
scripts/                         flyvis 轉換、實驗設定產生、子圖驗證及主機轉移工具
docs/                            進度、執行紀錄、資料來源與 GPU 主機說明
data/ runs/ artifacts/           原始資料、執行紀錄、模型；只有小型已驗證產物進 git
```

```mermaid
flowchart LR
  D[MaleCNS 官方表格] --> E[離線子圖萃取]
  F[官方 flyvis checkpoint] --> X[原生前端轉換與輸出比對]
  E --> P[共用感測前端與中央策略]
  X --> P
  S[2D 世界] --> O[影像小眼取樣、左右氣味、有效遮罩]
  O --> P
  S --> T[教師、critic、獎勵與評估]
  P --> A[動作 v、omega]
  A --> S
  P --> C[權重、圖、感測契約、model_card]
  C --> R[ROS 感測策略節點]
  G[Gazebo 世界與干擾節點] --> R
  R --> G
  G --> V[唯讀評估與 rosbag]
```

## 觀測、動作與記憶契約

| 項目 | 形狀／單位 |
| --- | --- |
| `vision` | float32 `[2,721]`，左右眼灰階值 `[0,1]` |
| `odor` | float32 `[2]`，左右非負濃度，任意濃度單位 |
| `valid` | float32 `[3]`，左眼、右眼、成對氣味的有效旗標 |
| 動作 | float32 `[2]`，`v` 為 m/s、`omega` 為 rad/s |
| 控制步長 | 50 ms，20 Hz |
| 神經步長 | 10 ms，每個控制步做 5 個子步 |
| 遞迴狀態 | 包含雙眼前端、ORN 適應與中央網路；回合間重置 |

`history_steps=10` 保留觀測儲存／暖啟動規格，策略每次只讀一個重取樣後的新控制步，持續更新隱狀態，不重複灌入整段歷史。訓練使用 32 步的截斷反向傳播；記憶本身不被硬性限制為 0.5 秒。

感測契約在 [configs/sensor_contract.json](configs/sensor_contract.json)。小眼採半徑 15 六角晶格；方向與取樣順序共用同一演算法，前端轉換使用相同座標表。相機為 160×120、水平 120°、向外偏 45°；垂直視野 104.821821° 對應同像素焦距。相機與氣味感測器的前後偏移、左右間距應和 SDF 一併修改。

## 重建資料與前端（一般不需要）

repo 已附上驗證過的子圖與前端。只有要修改萃取設定或重新驗證時才需要以下步驟。

### 子圖萃取

```bash
python python/connectome_extract/download.py --output data/raw          # 約 1.11 GB，不需要 token
python -m connectome_extract inventory --config configs/extraction/main.yaml
python -m connectome_extract extract --config configs/extraction/main.yaml
python scripts/verify_subgraph.py                                       # 對照原始表格的獨立檢查
```

萃取採感覺下游與 DN 上游的有界搜尋交集、突觸門檻及固定點修剪。每個保留的種子型別需可到 DN，子圖需弱連通且在預算內。目前設定的選擇理由寫在 `configs/extraction/main.yaml` 的 `selection_rationale`；候選型別掃描可用 `scripts/scan_candidates.py` 重跑。同資料同設定重跑兩次，產物位元相同。

### flyvis 前端

```bash
python scripts/export_flyvis.py \
  --network-dir /path/to/flyvis/results/flow/0000/000 \
  --sensor-contract configs/sensor_contract.json \
  --output artifacts/frontend/frontend.npz
```

轉換程式展開已學習參數，以灰階、閃光與移動刺激比對官方與原生模型輸出，通過才寫出產物。結果見 [docs/frontend_execution.md](docs/frontend_execution.md)。前端到 LC 種子的空間池化是可配置的工程假設，不是實測感受野。

## 訓練流程細節

```bash
python -m flytrack_train pretrain --config configs/train/pretrain_vision.yaml
python -m flytrack_train pretrain --config configs/train/pretrain_odor.yaml
python -m flytrack_train bc --config configs/train/bc.yaml
python -m flytrack_train ppo --config configs/train/ppo.yaml
```

各階段透過 `init_artifact` 接續同變體模型。預訓練 decoder 留在研究 checkpoint，不隨 actor 匯出；BC 與三輪 DAgger 的標籤來自教師，學生仍只看感測。PPO 使用獨立真值 critic、動作機率轉換、回合重置、終止／截斷分別處理與序列更新。各 CLI 支援 `--seed`、`--device`、`--output`、`--variant`、`--resume`。

研究用的 RL 階段有 PPO 和 ES（`python -m flytrack_train es --config configs/train/es.yaml`）。ES 是鏡像擾動、秩正規化的 OpenAI ES 風格實作，不是 CMA-ES。不論用哪一種，要加回正式鏈都必須另發 Decision，而且六個變體要用同一個算法和預算。

正式比較的預算：預訓練 240,000 步、BC／DAgger 150,000 步（[configs/evaluation_protocol.yaml](configs/evaluation_protocol.yaml) 2026-10-24 的修訂把 PPO 改為 0）。評估輸出逐回合 CSV／JSON、種子平均、bootstrap 95% 信賴區間及預先指定的 VO、VO-late 對 V／GRU／RS 比較（[configs/evaluation_protocol.yaml](configs/evaluation_protocol.yaml)）。未重新捕獲以截尾資料記錄，不能填成零秒；不會只以差異不顯著就宣稱等效。

## 匯出與 ROS／Gazebo

```bash
python -m flytrack_train export --config configs/train/bc.yaml \
  --artifact runs/bc/VO/seed_0/actor --output artifacts/VO
cp .env.example .env
docker compose --profile ml --profile sim build
docker compose --profile sim up sim policy eval viz
```

匯出包含 `weights.pt`、`graph.npz`、`frontend.npz`、`sensor_contract.json`、`model_card.json` 和檢查碼；部署時核對雜湊、步長、幾何和形狀，不相符就拒絕載入。Compose 有六個服務、兩種映像：extract／train 使用 ML，sim／policy／eval／viz 使用 ROS。沒有 NVIDIA 容器支援的主機可加 `-f compose.cpu.yaml` 並設定 `TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu`。

策略節點只訂閱 `/fly/*` 感測。單一感測超過 200 ms 以缺失輸入繼續，全部逾時停車；回合控制透過 `/connectome_policy_node/reset` 清除神經與感測緩衝。Foxglove bridge 使用 port 8765。

主要四模型的 Gazebo 批次評估與 lesion 分析：

```bash
python scripts/run_gazebo_matrix.py
python -m flytrack_train evaluate --config configs/train/evaluate_gazebo_recorded.yaml
python scripts/lesion_analysis.py --artifact artifacts/VO
```

lesion 的來源電流分析是描述性診斷，不能當成因果貢獻證明。ROS／Gazebo 部署鏈路已通過五回合 smoke 驗證，延遲仍未達標；這不是正式策略品質的驗收，證據與限制見 [docs/ros_execution.md](docs/ros_execution.md) 及 [#22](https://github.com/Nues0913/Drosophila_Tracking_System/issues/22)。

### 延遲指標的兩種時鐘

`use_sim_time` 用來計算回合、軌跡、感測過期和行為指標。`/fly/inference_latency_ms` 記錄實際推論的 wall time。完整 sensor-to-command 的因果計時已有契約與實作（`SensorTiming.msg`、`ControlTrace.msg`、`flytrack_eval.latency.CausalLatency`），已在 Gazebo smoke 中實測：CPU／GPU 的完整端到端 p95 為 55.62／56.46 ms（#22、PR #45），均未達計劃書的 50 ms。兩種時鐘不能相加，各階段的 p95 也不能相加代替端到端 p95；#20 維持原門檻，先以既有 bag 做逐筆、同時鐘的延遲診斷。

</details>

## 文件索引

- [專案狀態](docs/status.md)與 [V3 實驗狀態](docs/v3/status.md)
- [V3 工作規範](AGENT_TEAM_WORKFLOW.md)、[後續計畫](後續計畫.md)與[大實驗計劃書](docs/v3/大實驗計劃書.md)
- [V2 封存狀態](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/v2/status.md)與 [V2 封存計劃書](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/v2/大實驗計劃書.md)
- [V1 封存進度](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/status.md)與 [V1 主機紀錄](docs/gpu_hosts.md)
- [docs/execution_log.md](docs/execution_log.md)：執行環境與驗證證據
- [docs/data_sources.md](docs/data_sources.md)：資料來源、授權、雜湊
- [docs/requirements_traceability.md](docs/requirements_traceability.md)：計劃書驗收對照
- `python/*/…_NOTES.md`：各套件設計筆記

## 授權與引用

MaleCNS v1.0 資料依 CC BY 4.0 提供。引用時請註明 FlyEM／Janelia 等原始來源及子圖處理方式。視覺前端使用 [flyvis](https://github.com/TuragaLab/flyvis) 預訓練參數。[來源聲明](docs/v3/archive/NOTICE.md)列出原始論文、上游授權及本研究的轉換，[資料紀錄](docs/data_sources.md)提供版本與校驗值。

本庫未為整個專案指定統一授權。程式、資料與模型的再利用須分別確認適用條款。
