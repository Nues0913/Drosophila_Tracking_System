# 第 2 輪研究設定

[deployment_r2.yaml](deployment_r2.yaml) 是第二輪部署草案。它不授權執行。訓練遮蔽採 `hide_target`，部署兩端採 `blackout`。未選定兩個合格策略、部署種子、原生核心與封存雜湊，也沒有任何項目列入 `portable.RELEASES`。正式協定、模型登記、使用者指定本次外部主機是各自需要核對的條件。

先讀[專案記憶](../../docs/v3/MEMORY.md)與[研究計畫](../../docs/v3/大實驗計劃書.md)。新版正式協定須另立版本。**第 1 輪的 `evaluation_protocol.yaml` 和 `sources-r1.json` 僅供核查撤回的歷史資料。** 其中的 frozen 狀態記錄當時已凍結的規格，不賦予現在的執行資格。禁止繼續該輪的擬合、選型、封存、評估或部署。

`backbones.json` 對應公開的 V2 與 V1 歷史權重。第 2 輪從原始 V2 的神經迴路和下降神經元開始，排除先前外掛的所有讀出和 checkpoint。正式資料資格另依[狀態表](../../docs/v3/status.md)及新版協定判斷。
