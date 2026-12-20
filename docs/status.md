# FlyTrack 專案狀態

**V3 研究已結案，正式發行版仍為 [formal-v2](https://github.com/Nues0913/Drosophila_Tracking_System/releases/tag/formal-v2)。** [V3 研究發行版](https://github.com/Nues0913/Drosophila_Tracking_System/releases/tag/v3.0.0-research)包含原圖 A 的固定配方、主模型與四組對照、逐回合驗證資料及歷史診斷。所有 V3 模型均未取得部署資格。

## V3 的結果與證據

| 問題 | 已有證據 |
| --- | --- |
| 遮蔽時減碰能否改善追蹤 | 相對 VO2，Wind 的 VO3 碰撞少 168／1,000，成功少 26／1,000。Puff 碰撞少 188／1,000，成功多 52／1,000。[逐種子結果](v3/固定配方結果.md) |
| 氣味和風向有無增益 | 相對純視覺，VO3 的 Wind 遮蔽成功率提高 12.5 個百分點。[對照與統計](v3/固定配方結果.md#其他預登記驗收) |
| 能否主張原連接體必要 | 特定神經元與迴路的干預未通過全部預登記條件。[因果結果](v3/固定配方結果.md#神經干預與結構驗證) |
| 能否部署 | 兩引擎逐回合符合 89／96 對。四組 p95 均小於 50 ms，仍漏 18 個命令週期。[工程驗收](v3/固定配方結果.md#雲端部署) |

## 閱讀與重現

1. 從[實驗導覽](v3/status.md)辨認開發、歷史對照、固定配方和正式驗收。研究設計見[計劃書](v3/大實驗計劃書.md)。
2. 在儲存庫根目錄執行 `python3 -IBu scripts/v3/check_results.py`，直接核對已提交的統計表。
3. 要從逐回合資料開始，依[離線重算指南](v3/重現指南.md)取得查核包。需要續查權重時，按[下載索引](v3/archive/release-endpoints.csv)選取模型。來源與授權見[第三方聲明](v3/archive/NOTICE.md)。

歷史執行環境及暫存副本已退役。後續可檢驗的問題見[研究限制與後續方向](../後續計畫.md)。舊工作紀錄沒有授予重訓、部署或啟用資源的權限。

## 歷史版本

- **V2** 的正常追蹤、相較 V1 的改善與吞吐量通過驗收。多感官優勢與結構不劣性未通過。詳見[正式報告](v2/report.md)、[凍結協定](../configs/v2/evaluation_protocol.yaml)、[封存進度](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/v2/status.md)及[封存計劃書](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/v2/大實驗計劃書.md)。
- **V1** 的逐日進度、揭露編號、舊主機測量與探索紀錄已移出本頁。舊文件引用的日期與編號請查閱[原始進度紀錄](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/status.md)及[正式報告](formal_v1_report.md)。
