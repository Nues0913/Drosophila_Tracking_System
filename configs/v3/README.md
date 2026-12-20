# V3 研究設定與適用範圍

研究已結案。重算請先讀[公開資料指南](../../docs/v3/重現指南.md)，正式結果以[固定配方的五種子報告](../../docs/v3/固定配方結果.md)為準。

| 設定 | 用途 | 不能據以推論的事項 |
| --- | --- | --- |
| [fixed_conflict.yaml](fixed_conflict.yaml) | 最終登記 `fixed-conflict-a-v1`。原圖 A，五種子，VO3、V3、O3、RW3、ER3 各五份終點 | 採用固定配方不表示任何種子通過開發六關 |
| [circuit_dev.yaml](circuit_dev.yaml) | 第 2 輪開發與機制研究。記錄感測、讀出與 D3 錯位窗口 | 開發回合不併入正式驗收 |
| [backbones.json](backbones.json)、[fixed_v1.json](fixed_v1.json) | 歷史基座與 V1 對照的檔案雜湊 | 檔案身分不能證明不同架構或訓練方法等價 |
| [deployment_r2.yaml](deployment_r2.yaml) | 凍結的工程比較，僅使用種子 1 的 VO3 與純視覺 V3，兩者的套件雜湊登記在 [portable.py](../../python/flytrack_v3/portable.py) | 工程測試登記未授予部署資格。逐回合一致性和命令頻率未過 |
| [evaluation_protocol.yaml](evaluation_protocol.yaml)、[sources-r1.json](sources-r1.json) | 已撤回的第 1 輪，僅留原始稽核依據 | 禁止沿用於續訓、選型、正式驗收或部署 |

主矩陣與訓練採用 `hide_target`，工程比對兩端均採用 `blackout`。兩者的視覺條件不同。正式回合、工程配對與干預各用獨立種子範圍。詳見[驗收設計](../../docs/v3/大實驗計劃書.md#5-行為統計與工程驗收)。
