# FlyTrack 專案狀態

**目前開發 V3，最終交付期限為 2026-12-23 11:59（UTC+8），即 03:59 UTC。** 最新正式成果仍是 [formal-v2](https://github.com/Nues0913/Drosophila_Tracking_System/releases/tag/formal-v2)。

## 現在的工作

V3 以封存點 `e087d52` 為起點。Codex 單人負責全部決策與執行，僅能寫入 `v3`。其他分支及歷史版本唯讀。訓練優先使用 Google Colab，也可使用本機和其他線上 GPU 平台。**Gazebo 正式部署驗證禁止在本機執行。每次開始、續跑或重試前都要通知使用者，等候指定本次外部主機。** 詳見[專案記憶](v3/MEMORY.md)。

**2026-12-13 03:27（UTC+8）起，第 1 輪外掛讀出撤回。** 已停止工作程序並釋放實驗用 T4。原有 82 個單元及 30 份 checkpoint 只保留作[稽核](v3/撤回紀錄.md)。沒有 V3 正式成果，既有進度不移轉至新研究。

研究回到論文的 MaleCNS 神經迴路。感測必須經迴路傳遞，動作只讀十個指定下降神經元，記憶依靠神經動態。V2 的風場遮蔽瓶頸為碰撞 41.7%、成功 19.9%。開發時先跑雙世界觀測 DAgger，只有兩世界正常、噪聲和合併非遮蔽接觸五項均達標的 VO2 學生才能進入新一輪循環 PPO。補行審查前的縮小預算 PPO 只保留作失敗對照。詳見[當前進度](v3/status.md)。

第 2 輪已檢查 15 個原圖模型和 10 個結構對照。VO2 種子 1 在風場遮蔽 128 個開發回合中成功 23 次，碰撞 61 次，其中 58 次碰到目標。PFL3 靜默、PFNa 回饋邊切斷、重接線與速度係數交換均已做閉環開發對照。在獨立的機制回合，同換核心與 DNb05 係數減少了風場遮蔽接觸，成功數仍與 VO2 相同。詳見[審查與修訂](v3/審查修訂.md)。尚無結構必要性或正式驗收結論。

| 想查的內容 | 文件 |
| --- | --- |
| 當前里程碑、執行紀錄、未完成項目 | [V3 實驗狀態](v3/status.md) |
| 執行版本、檔案核對、中斷還原與接續 | [V3 重現指南](v3/重現指南.md) |
| V2 結果、優先改善項目 | [後續計畫](../後續計畫.md) |
| 實驗設計、比較方法、檢測清單與時程 | [V3 大實驗計劃書](v3/大實驗計劃書.md) |
| 決策權、唯讀範圍、算力與交付 | [單人工作規範](../AGENT_TEAM_WORKFLOW.md) |

## 歷史版本

- **V2** 的正常追蹤、相較 V1 的改善與吞吐量通過驗收。多感官優勢與結構不劣性未通過。詳見[正式報告](v2/report.md)、[凍結協定](../configs/v2/evaluation_protocol.yaml)、[封存進度](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/v2/status.md)及[封存計劃書](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/v2/大實驗計劃書.md)。
- **V1** 的逐日進度、揭露編號、舊主機測量與探索紀錄已移出本頁。舊文件引用的日期與編號請查閱[原始進度紀錄](https://github.com/Nues0913/Drosophila_Tracking_System/blob/team-archive-2026-11-28/docs/status.md)及[正式報告](formal_v1_report.md)。
