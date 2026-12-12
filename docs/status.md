# FlyTrack 專案狀態

**目前開發 V3，最終交付期限為 2026-12-23 11:59（UTC+8），即 03:59 UTC。** 最新正式成果仍是 [formal-v2](https://github.com/Nues0913/Drosophila_Tracking_System/releases/tag/formal-v2)。

## 現在的工作

V3 以封存點 `e087d52` 為起點。Codex 單人負責全部決策與執行，僅能寫入 `v3`。其他分支及歷史版本唯讀。運算資源限本機、Google Colab 和其他線上 GPU 平台，GPU 工作優先使用 Colab。

[V3 第 1 輪協定](../configs/v3/evaluation_protocol.yaml)已凍結。根據[調研與歷史重算](v3/調研.md)，現採兩階段循環讀出，保留 V2 骨幹和原始成功規則。V2 風場遮蔽碰撞率為 41.7%，成功率為 19.9%。本輪在新回合重測 VO2，兩項配對差異均需通過校正檢定。

目前使用本機 ARM64 及 Colab T4。世界檢查 16 格已通過，六組策略依序訓練與選型。只有全部選型結果封存後才評分。部署開發測試已能追蹤感測到指令的完整延遲，本機 p95 仍超過 50 ms。**V3 尚未完成正式驗收。**

| 想查的內容 | 文件 |
| --- | --- |
| 當前里程碑、執行紀錄、未完成項目 | [V3 實驗狀態](v3/status.md) |
| V2 結果、優先改善項目 | [後續計畫](../後續計畫.md) |
| 實驗設計、比較方法、檢測清單與時程 | [V3 大實驗計劃書](v3/大實驗計劃書.md) |
| 決策權、唯讀範圍、算力與交付 | [單人工作規範](../AGENT_TEAM_WORKFLOW.md) |

## 歷史版本

- **V2** 的正常追蹤、相較 V1 的改善與吞吐量通過驗收。多感官優勢與結構不劣性未通過。詳見[正式報告](v2/report.md)、[凍結協定](../configs/v2/evaluation_protocol.yaml)、[封存進度](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/v2/status.md)及[封存計劃書](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/v2/大實驗計劃書.md)。
- **V1** 的逐日進度、揭露編號、舊主機測量與探索紀錄已移出本頁。舊文件引用的日期與編號請查閱[原始進度紀錄](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/status.md)及[正式報告](formal_v1_report.md)。
