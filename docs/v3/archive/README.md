# FlyTrack V3 研究歸檔

**研究已結案，所有模型均未取得部署資格。** [v3.0.0-research](https://github.com/Nues0913/Drosophila_Tracking_System/releases/tag/v3.0.0-research) 保存原圖 A 的 `conflict` 配方、五個種子和四組等預算對照。舊版 [formal-v2](https://github.com/Nues0913/Drosophila_Tracking_System/releases/tag/formal-v2) 獨立保留。

## 主要發現

相同遮蔽場景下，VO3 在兩個世界都減少碰撞，Wind 卻有更多回合因超距而失敗。Wind 的 415 回原始碰撞中，72 回轉為成功，126 回轉為超距。每個世界各有 1,000 對回合。

| 世界 | VO2 → VO3 成功 | 碰撞 | 超距 |
| --- | ---: | ---: | ---: |
| Wind | 196 → 170 | 415 → 247 | 311 → 520 |
| Puff | 339 → 391 | 393 → 205 | 204 → 332 |

五個種子都未通過開發六關。正式測試中，VO3 的 Wind 遮蔽成功比純視覺 V3 多 125 回。相對雙模態 VO2 的成功與減碰聯合條件、G-C 和部署工程驗收未過。雲端測試中兩個引擎逐回結果有 89／96 對相同，四組感測延遲 p95 均低於 50 ms，仍有 18 次漏週期。神經干預結果不足以證明原拓樸的必要性。第 1 種子參與過開發選型，報告另列種子 2–5。

## 按用途下載

| 需求 | 檔案 |
| --- | --- |
| 閱讀結論 | [完整報告](https://github.com/Nues0913/Drosophila_Tracking_System/blob/v3.0.0-research/docs/v3/固定配方結果.md) 和 [統計表](https://github.com/Nues0913/Drosophila_Tracking_System/tree/v3.0.0-research/docs/v3/固定配方統計) |
| 分世界和種子比較 | [validation.html](https://github.com/Nues0913/Drosophila_Tracking_System/releases/download/v3.0.0-research/validation.html) 下載後以瀏覽器離線開啟 |
| 重算論文數據 | [verification.zip](https://github.com/Nues0913/Drosophila_Tracking_System/releases/download/v3.0.0-research/verification.zip) 含 3,872 個內容檔、逐回資料、40 份推論模型所需檔案、凍結來源與重算程式 |
| 取得個別完整存檔 | [release-endpoints.csv](https://github.com/Nues0913/Drosophila_Tracking_System/releases/download/v3.0.0-research/release-endpoints.csv) 有 25 列含直接下載連結、種子、硬體、來源版本與內外層 SHA-256 |
| 查閱完整程式 | [research-source.zip](https://github.com/Nues0913/Drosophila_Tracking_System/releases/download/v3.0.0-research/research-source.zip) 保存標籤指向的 Git 目錄樹，含設定、測試、文件、子圖及依賴鎖檔 |
| 追溯來源 | [資料與第三方授權](https://github.com/Nues0913/Drosophila_Tracking_System/releases/download/v3.0.0-research/NOTICE.md) 和 [發行檔雜湊](https://github.com/Nues0913/Drosophila_Tracking_System/releases/download/v3.0.0-research/SHA256SUMS) |

### 只重算正式研究

在新的資料夾執行。前兩個檔案合計約 152 MB。解壓後約 931 MB，還需重算輸出和 Python 環境的空間。專案工作機須依規範使用已掛載的暫存磁碟。

```bash
base=https://github.com/Nues0913/Drosophila_Tracking_System/releases/download/v3.0.0-research
curl --fail --location --remote-name "$base/verification.zip"
curl --fail --location --remote-name "$base/verify_release.py"
echo '7dbcf3d71b6d5d54ded51a3e1ed6f698fe4f321c7d124851b05095570c639968  verification.zip' | sha256sum --check -
python3 -IBu verify_release.py . --extract evidence
```

`verify_release.py` 只需 Python 3.11 以上的標準庫。它按固定查核包雜湊及內部清單驗證，並檢查同目錄內已下載的終點檔。沒有下載完整訓練存檔時會顯示 `0 of 25`，仍可重算。若已下載所有發行附件，在同一目錄執行 `python3 -IBu verify_release.py . --all`。GitHub 自動產生的兩份 Source code 壓縮檔不列入附件清單。

只要核對既有評分，可直接執行下列指令。它們不需要 GPU、ROS 或 Gazebo。

```bash
python3 -IBu evidence/tools/matrixcheck.py evidence evidence/analysis --full
python3 -IBu evidence/tools/check_engineering.py evidence
python3 -IBu evidence/tools/accelerators.py evidence
```

完整重算使用 Python 3.12 與 CPU。先在上述資料夾選擇符合作業系統的鎖檔。

```bash
case "$(uname -sm)" in
  "Linux x86_64") lock=evidence/source/requirements/ml-cpu-py312.lock ;;
  "Linux aarch64")
    lock=replay-linux-arm64.lock
    curl --fail --location --remote-name "$base/$lock"
    ;;
  *) echo '請使用 Linux x86_64 或 Linux aarch64 環境' >&2; exit 1 ;;
esac
uv venv --python 3.12 audit-env
uv pip install --python audit-env/bin/python --require-hashes -r "$lock"
audit-env/bin/python -IBu evidence/tools/replay.py recomputed
```

輸出資料夾 `recomputed` 須尚未存在。完整流程核對 140 份受保護來源、68 份凍結 V2 檔及 460 份原始封包收據，重載 25 個終點策略和 15 個參考模型。它從 64,000 回主矩陣、22,000 回行為干預與 100,000 回神經干預重算 21 項檢定，另核對工程紀錄。最後會列印 `VERIFIED_FROZEN_EVIDENCE`。工程結果中的 `False` 是原始驗收結論。此流程驗證既有證據，不含訓練、模擬器啟動或重跑硬體量測。

### 取回完整終點

`variant` 是評測模型。壓縮檔沿用訓練時的父模型名稱，請依 `asset` 與 `url` 下載並保留原檔名。五個主模型的 `role` 為 `main`。所有終點都使用第 306 次更新，共 10,027,008 個環境步。25 份合計 7,691,004,105 位元組。

| 評測模型 | 檔名與種子 | 用途 |
| --- | --- | --- |
| VO3 | `conflict-306.zip`、`VO2-2-u306.zip` 至 `VO2-5-u306.zip` | 雙模態主模型 |
| V3 | `V2-1-u306.zip` 至 `V2-5-u306.zip` | 純視覺 |
| O3 | `O2-1-u306.zip` 至 `O2-5-u306.zip` | 氣味與風向 |
| RW3 | `RW2-1-u306.zip` 至 `RW2-5-u306.zip` | 重接線 |
| ER3 | `ER2-1-u306.zip` 至 `ER2-5-u306.zip` | 隨機圖 |

每份完整存檔內有 `checkpoint.pt`、`model_card.json`、`vectors.pt` 與 `HASHES.sha256`。種子 1 的主模型沿用開發終點，三個內容檔放在壓縮檔根目錄。其他 24 份的內容位於 `ppo/306/`。例如核對種子 1 與 2 的主模型時，可在上文解壓後執行以下命令。

```bash
curl --fail --location --remote-name "$base/conflict-306.zip"
curl --fail --location --remote-name "$base/VO2-2-u306.zip"
python3 -IBu evidence/tools/endpoints.py evidence conflict-306.zip VO2-2-u306.zip
```

## 歷史附件

每包附有說明、原始相對檔名對照 `origins.csv` 及 `SHA256SUMS`。各包獨立解壓。開發、隔離或撤回結果不計入正式驗收。

| 附件 | 內容 |
| --- | --- |
| `history-early.zip` | 撤回評分、舊世界問題與修復依據。不含撤回的 R4 模型權重 |
| `history-sensing.zip` | GRU2 歷史對照、感測時序、氣味與風向、神經干預資料 |
| `history-trials.zip` | 乾淨 D3 共用起點、早期對照、探索尺度及各輪候選的終點向量、評分、失敗與測速紀錄 |
| `history-mechanism.zip` | A 與隔離 B 的結構、B 種子 1 基座與消融、傳播及短期動態。B 未採用 |
| `history-extension.zip` | 延長研究 E1、E2 的驗證資料、終點與校準數值 |
| `history-equilibrium.zip` | 停止選型前已完成的本機訓練比較、預登記、分析程式與原始數值。未完成部分沒有驗收結論 |

## 歸檔範圍

發行版保持主查核包及 25 份完整終點的原始位元組。原始 `drive_object`、雲端執行環境識別碼與本機路徑是執行當時的來源記錄。現行下載位置以本頁和 `release-endpoints.csv` 為準。歷史試驗只保存能支持判讀與複查的選錄。主查核包保留訓練中間檔的收據，未收錄所有中途快照、重複資料、可重建的快取或舊工作環境。歷史腳本可能引用已退役的位置。

原始量測可重算，重訓能否逐位重現取決於軟體、硬體和隨機狀態。僅使用已核對來源與雜湊的模型。研究結案不授權繼續訓練、啟動雲端資源或部署。
