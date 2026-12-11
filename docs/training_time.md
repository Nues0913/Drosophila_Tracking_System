# 訓練時間（2026-10-28，2026-10-29 補上正式矩陣實測，2026-10-31 補上 2D 評估實測，2026-11-04 補上事後 GRU 實測）

## 2026-10-29 正式矩陣實測（main `35432c3`，`--jobs 2 --keep-going`）

| 主機 | 鏈 | 階段 | 環境步數 | 牆鐘 | 上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4060（F1，seed 0／2／4） | 18 | 48 | 7,020,000 | 13.42 h | 36 h |
| 4070（F2，seed 1／3） | 12 | 32 | 4,680,000 | 7.80 h | 24 h |

- 牆鐘取自 `execution_plan.json` 的開始與完成時間，包含審計、各階段後的 dn_health 與 G4 gate。兩台都一次跑完，沒有中斷或續跑。
- 4060 各階段（含 gate）的平均耗時，依 #80 的交付留言：pretrain_vision 15.5 分鐘（2.4–32.6）、pretrain_odor 36.4 分鐘（2.0–100.5）、BC 42.9 分鐘（13.5–81.6）。4070 每條鏈的秒數見 #81 的交付留言。
- 下表的外推是「訓練加上主要 2D 評估的串行等效」，而實測只有訓練、而且是兩個工作並行，所以兩者不能直接相除。2D 評估另列在下一節。
- 原始資料在 release `formal-v1` 的兩個訓練包，見 [status.md](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/status.md) 的 2026-10-29 一節。

## 2026-10-31 2D 正式評估實測（main `35432c3`，30 個 actor × 四情境 × 100 回合）

| 評估 | 主機 | 回合 | 牆鐘 | 上限 |
| --- | --- | ---: | ---: | ---: |
| F3 curved（`evaluate.yaml`，`--device cuda`） | 4060 | 12,000 | 5.34 h（19,225 s） | 12 h |
| F4 wander（`evaluate_wander.yaml`） | 4070 | 12,000 | 3.30 h（含審計 3.32 h） | 12 h |

- 牆鐘取自兩包的 driver log，都一次跑完、退出碼 0。F3 期間 GPU 使用率中位數 36%，主要受 CPU 上的模擬限制（從監控推論，沒有另外做 profiling）。
- 兩台主機的硬體不同，不能把兩個數字當成 curved 和 wander 的速度差。
- 已登記比較的重新彙總（PR #83）在 CPU 上不重跑模擬，每份約幾分鐘。

## 2026-11-04 事後 GRU 實測（#87，main `93ec7cd`，4060）

| 工作 | 內容 | 牆鐘 | 上限 |
| --- | --- | ---: | ---: |
| P1 訓練 | GRU × seed 0–4，`--jobs 2`，含 prepare 和 dataset 重新產生 | 1.22 h | 8 h |
| P2 curved | 只評估 GRU，2,000 回合 | 1.03 h | — |
| P2 wander | 只評估 GRU，2,000 回合 | 1.05 h | — |

- 每個階段的平均耗時：pretrain_vision 6.1 min、pretrain_odor 5.8 min、bc 12.9 min，GRU 沒有連接體核心，所以很快。
- P2 合計 2.08 h，上限是 6 h。

## 2026-10-28 外推（正式矩陣開跑前）

正式鏈依 #35 選項 D 只跑 pretrain → BC/DAgger；PPO 為研究項目。#4 的兩台 no-KC VO A 試跑已交付，#10 以此重估資源，不減少 6 變體 × 5 seed 或 240k pretrain／150k BC 步數。

| 主機 | 已觀測的 A 鏈口徑 | 18／12 條鏈訓練＋主要 2D 評估的串行等效外推 |
| --- | --- | ---: |
| 4060，seed 0 | runner 3,525.74 s，包含審計、pretrain、BC 與 gate；不重複加入額外獨立 DN probe | 約 23.9 h（18 條） |
| 4070，seed 1 | 監督器 active 5,890.6 s 扣除診斷 3,304 s，訓練／審計／恢復餘額 2,586.6 s | 約 12.0 h（12 條） |

每條另預留 75 s 給新 G4；主要評估由 600 回合的試跑等比例估到四情境 400 回合。4070 的餘額不是純訓練時間；暫停不計入 active，不能把跨暫停的頭尾時間直接當耗時。完整計算與原始包見 [協定凍結依據](protocol_freeze_2026-10-28.md#10時間重估是外推不是完整矩陣實測)。

**NOT VERIFIED**：全變體、較難 seed、修正後 GRU 與兩個工作同時執行的實際耗時。表格不是上限，沒有把 jobs=2 當兩倍加速，也不含 Gazebo、額外 lesion、展示或重試。保留 **48–72 小時工作目標**；正式配置為 4060 seed 0／2／4、4070 seed 1／3，兩台各 `--jobs 2 --keep-going`，工程失敗強制停止規則依 #25。

[#77](https://github.com/Nues0913/Drosophila_Tracking_System/issues/77) 的有效參數預算與評估重算核對已修正，#20 的協定已交付；PR #79 已合併，PM 已在 #28 凍結 main `35432c3` 並派工（Decision 6471391440）。

## 2026-10-16 至 19 的歷史紀錄

以下保留舊圖與含 PPO 的舊鏈估計；其中的 265 工作小時、縮短 PPO 等選項不適用目前 BC-only 正式鏈。

> **2026-10-19 更新**：兩台 GPU 主機的同版本基準見 [#21](https://github.com/Nues0913/Drosophila_Tracking_System/issues/21) 與 [status.md](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/status.md#速度2026-10-1821)。調整 Windows 電源模式和 HAGS 之後，RTX 4060 的 PPO 單程序從 103 升到 239 步／秒，雙程序合計 351；RTX 4070 是 307／337。兩台分攤時，2M 步的 PPO 矩陣每台約 1.5～2 天。下方的 104 步／秒和「265 工作小時」是 2026-10-16 的舊數字，只保留作歷史紀錄。縮短方案（選項 3「PPO 降到 500k」）要等 [#35](https://github.com/Nues0913/Drosophila_Tracking_System/issues/35) 證明 PPO 能改善 BC 才能決定，見 [#10](https://github.com/Nues0913/Drosophila_Tracking_System/issues/10)。選項 2 已改成兩台主機分攤；選項 4「種子降到 3 個」不採用。

硬體：RTX 4060 Laptop 8 GB、Ryzen 7 7735HS（16 執行緒）、16 GB RAM（WSL 配置 12 GB＋4 GB swap）。加速的程式在 commit `8496452`，細節見 [status.md](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/status.md) 與 [gpu_hosts.md](gpu_hosts.md)。

## 已完成的加速（實測）

| 項目 | 加速前 | 加速後 |
|---|---|---|
| V seed 0 視覺 pretrain（240k 步） | 估計約 27 小時 | **34 分鐘** |
| ├ 資料收集 | 38 分鐘 | 約 10 分鐘 |
| └ 每 epoch | 81 分鐘 | 約 2.4 分鐘（第 11 epoch 提早停止，取第 8 個） |
| PPO 吞吐量 | — | 1 個工作約 104 步／秒；2 個合計 175；3 個合計 231（每個約 1.5 GB RAM） |

主要手段：凍結感覺碼只算一次並重用、前端 spmm 改 node-major（3–7×）、中央核心每窗口組一次矩陣並融合 Euler 子步、環境在子行程平行、pretrain／BC 每批 16 條回合的 TBPTT 加提早停止、評估批次化、runner 可同時跑多條鏈（`--jobs`）。

正式 BC 配方不啟用轉向偏差置中（`train.center_turn_bias: false`），因為 #73 的 GPU
閉迴路對照未通過。設為 `true` 時的行為與事後工具見 [TRAIN_NOTES](../python/flytrack_train/TRAIN_NOTES.md#bc-結束時的轉向偏差置中73)。

試過但沒有採用：`torch.compile`（只快約 20%）、sparse 中央核心（慢 3 倍）、TF32（沒有幫助，保留 `--tf32` 開關、預設關閉）。

## 完整實驗的時間估計

- 全部約 **265 個工作小時**；同時 3 個工作時約 **4～5 天**。
- PPO 約占 80%（約 216 工作小時），評估約 4～5 小時（估計）。
- 小規模驗證實測：BC 6 萬步（正式預算的一半）花 35 分鐘，正式 BC 估計 1～1.5 小時，比原先估計的 1 小時略長；最後一輪因 `min_delta: 0` 跑滿 30 epoch，改成約 0.5% 可省時間（見 [dn/diagnosis_2026-10-16.md](dn/diagnosis_2026-10-16.md)）。

## 縮短到 12 或 6 小時的選項（待決定）

單台筆電在不改實驗設計的情況下做不到。可行的選項：

1. **再做工程最佳化**（環境渲染、CUDA Graphs）：預估 1.5～3 倍，不確定。
2. **把種子分到 5 台機器**：每台約 18～24 小時。
3. **PPO 從 2M 步降到 500k 步**。
4. **種子從 5 個降到 3 個**。
5. **租用雲端機器**。

2＋3 合併約為每台 7～9 小時。3、4 會改變實驗設計，需要組內決定。

另外，DN 問題（見 [dn/diagnosis_2026-10-16.md](dn/diagnosis_2026-10-16.md)）在修好之前，正式長時間訓練沒有意義；建議先解決 DN 問題，再決定時間方案。
