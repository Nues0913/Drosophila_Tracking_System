# ROS／Gazebo 實際執行紀錄

起始紀錄：2026-10-15。本頁按日期保留歷史狀態；當時的待驗證項目不代表目前仍未執行。後續閉環證據與測試收集結果見下方 2026-10-19 各節，最新離線診斷與 profiler 進度見本頁末節。

## 環境與秘密隔離

- 本機 Ubuntu 26.04.1，x86_64，Docker Engine 29.9.0，Compose v5.6.0；daemon 可用。
- 主機記憶體約 15 GiB，磁碟可用約 267 GiB。桌面與既有程式維持運行；ROS 首次驗證使用 CPU torch、軟體渲染，不占用其 GPU。
- 這是本機執行環境：沒有 `/etc/codex/network-policy.json`，HTTP(S)／ALL proxy 與 `CODEX_PROXY_CERT` 均未設定。沒有變更 DNS、代理、Docker daemon、驅動或系統權限。
- Docker 指令使用空白臨時 `DOCKER_CONFIG=/tmp/flytrack-docker-anonymous` 及 `--env-file /dev/null`，僅匿名存取公開映像，不讀 `~/.docker/config.json`、專案 `.env` 或 neuPrint token；原設定不變。

## 已執行

1. 預設 Compose 與 CPU override 的 `config --quiet` 均回傳 0。
2. 公開 ROS 基底已開始拉取：`osrf/ros:lyrical-desktop-full-resolute@sha256:956cc9eeb9f2dcae30c659ea1c2ad985dc8fc6f25a4a70d8f485106311b0c8c6`。
3. apt 已找到 Lyrical 的 `ros-gz`、`foxglove-bridge`、`launch-testing` 套件，並開始安裝；Python 3.14 的 torch 2.9.1 CPU wheel 已成功下載。

建置命令（此覆寫僅作用於該次命令）：

```bash
DOCKER_CONFIG=/tmp/flytrack-docker-anonymous \
TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu \
  docker compose --env-file /dev/null --profile sim build sim
```

首次建置 log：`/tmp/flytrack-ros-build.log`。目前仍須完成 `colcon build`、映像啟動與實際 world／感測／重置檢查。

## 驗證邊界

`scripts/validate_ros_world.py` 是 world／bridge 診斷工具，暫時提供 reset 回覆並發布低速診斷命令，以檢查雙眼影像、氣味、姿態、實際位移和兩個回合。它沒有學習策略；輸出不算追蹤效能、不算真值隔離測試。必須與正式策略在不同 DDS domain 執行。

真正策略 artifact 備妥後，仍須另外執行感測到控制、看門狗、模型 reset、真值隔離、rosbag 完整性及 Gazebo 正式矩陣。既有 sensor age 與 inference wall time 不是完整 sensor generation 到 command 的 wall-time 因果量測。

官方配對依據：[Gazebo ROS 安裝](https://gazebosim.org/docs/jetty/ros_installation/)、[ros_gz 版本表](https://github.com/gazebosim/ros_gz/tree/ros2)、[OSRF Docker 定義](https://github.com/osrf/docker_images)。Lyrical 使用 Jetty 的 ROS vendor 套件；未新增 Gazebo 自家 apt 來源。

## ROS topic 與重置（設計）

原始感測 `/sim/camera/{left,right}/image_raw`、`/sim/odor` 只送干擾節點；策略只讀 `/fly/camera/{left,right}/image_raw`、`/fly/odor`。`/world/agent/pose`、`/world/target/pose`、`/world/scenario` 留在 world 與 eval 邊界。

`/cmd_vel` 由策略發布；回合管理器在 inactive／reset 階段發布零速度，評估器不能發布控制。`/fly/neural_activity` 與額外 `/fly/inference_latency_ms` 為診斷，`/eval/metrics` 為每回合結果。

回合管理器先關閉感測轉送並呼叫 `/connectome_policy_node/reset`，持續零速停穩，再重置 agent/target pose，第二次清除策略緩衝，所有服務成功後才開新回合。氣味與軌跡按照同一事件種子與模擬起點重建。部署第一次控制前等待三路新感測；真值缺失會讓評估回合標記 invalid，不從少量好樣本宣告成功。

`scripts/run_gazebo_matrix.py` 提供後續批次編排，錄製彙總核對每回合 model_card SHA-256。這兩段程式碼尚未實際執行。


# 2026-10-19 本機首輪閉環驗證

## #22：單回合、5回合reset與延遲

這是部署鏈路的工程驗證，使用舊 VO smoke actor，不是策略品質或正式比較結果。
**單回合與5回合流程已實跑，5回合 invalid=0/5；完整因果延遲 p95 尚未達50ms，實體速度也沒有直接Twist量測，Issue維持開啟等待PM判讀。**

## 版本與環境

- 起點 main `83f57d1`，用獨立worktree與固定原始碼副本建置。實跑包含 #38／#39 的局部修正：PR #41（recorder的 `--topics` 與Compose的SIGINT）、PR #40（ControlTrace固定陣列轉Python int）；均已由PM審查合併。三個相關runtime檔的內容與合併後main `2009798`一致，雜湊對照附在交付包。
- Windows／WSL2 Ubuntu24.04，i7-13700HX；Docker Desktop4.43.2／Engine28.3.2，24 logical CPUs、約15.5GiB記憶體。容器Ubuntu26.04、ROS Lyrical、Gazebo10.5.0、Python3.14.4、torch2.9.1+cpu。
- CPU推論、軟體渲染；沒有使用GPU訓練、沒有改控制頻率／感測契約／模型。
- Ubuntu的Docker WSL整合未啟用；已啟動既有Desktop，改由Windows CLI＋固定tracked-only Windows Temp副本完成build／Compose／bind。沒有讀專案.env或既有Docker登入，使用獨立空auth config。無需為本次驗證另外啟用WSL整合。
- actor：#21已驗證的舊smoke，model card SHA-256=`7ccff60ad0620b4ec5275eba48f1d8a8aece59d6b73a8594d93fdd69360f5fdc`。PM在#22明確允許此用途；不把它當作#36正式G2產物。

## 實際執行與結果

1. 現有Dockerfile成功建置，colcon build完成。
2. `colcon test`實際exit5：三個Python套件未收集tests，不能報通過；另開#42追蹤。直接執行既有latency pytest為3passed；#39新回歸加入後ROS映像內4passed；真值隔離launch test為2passed且節點乾淨退出。
3. 以獨立reset診斷服務、沒有學習策略的world probe，完成2回合／4次reset，errors為空；clock遞增、agent有實際位移。雙眼約30Hz、odor約50Hz、pose50Hz，來源計時覆蓋100%。這不是策略回合。
4. 改為真實policy＋evaluator＋recorder，先1回合、再5回合。每回合上限60s，舊smoke在碰撞時正常提前結束；這不使回合invalid，也不代表策略品質通過。
5. 單回合有效；5回合全有效、真值採樣coverage均1.0。policy實際訂閱清單只有clock與fly路徑，沒有world/sim/eval真值訂閱。

| 回合（multi） | sim執行秒 | valid | truth coverage | 完整因果p95（episode metric，ms） |
| --- | ---: | --- | ---: | ---: |
| 0 | 25.089 | True | 1.000 | 58.157 |
| 1 | 22.749 | True | 1.000 | 59.287 |
| 2 | 22.597 | True | 1.000 | 53.028 |
| 3 | 28.098 | True | 1.000 | 51.259 |
| 4 | 18.748 | True | 1.000 | 52.580 |

全部回合使用固定normal、curved／puff與原感測契約；single seed1650000100，multi從1650000200起。所有策略結果均保留，沒有挑掉碰撞回合。

## Reset與資料隔離

- world診斷直接計數4次reset（兩回合各兩次）。實際5個policy回合均有inactive/resetting/active/completed事件，啟動路徑在SetEntityPose和兩次policy reset都回成功後才進active；這是狀態機與事件的佐證，**未另外錄製service RPC事件，不把它說成獨立抓到10筆RPC**。
- bag中每段completed到下一active之間，三路fly感測的新source stamps均為0；新回合推論選入前一回合sample的次數為0。
- 每回合第一個三路全有效command出現在active後414、52、47、51、48ms，均小於1s；最後一個input實際到達到該command發布的wall time約18.4～25.1ms。
- 重置後第一筆agent位置距要求位置最大約7.61µm。第一個有效command前，由pose差分推得的最大平面速度約0.000369m/s（0.369mm/s），其餘四回合為0。
- **尚未直接量Gazebo Twist／速度component；不能宣告實體速度被精確清零。** 上述微小位移／速度只能作為停止與重置觀測，不能代替速度清零的獨立證據或2D/Gazebo一致性校準。

## 延遲與頻率

完整因果延遲依既有SensorTiming／ControlTrace／CausalLatency契約：同一host的CLOCK_MONOTONIC，取該command實際使用的最舊有效sample，由source至完成cmd_vel publish。**不是模擬時鐘age或單獨inference時間。**

| 指標（multi5） | p50 ms | p95 ms | 範圍 |
| --- | ---: | ---: | --- |
| contributing sensor age | 22.000 | 37.450 | 模擬時鐘，control開始時；不含本次推論耗時 |
| 模型處理 wall | 17.024 | 24.763 | inference_latency topic，2352筆 |
| 完整sensor→command wall | 37.544 | 55.623 | 整個bag的2352筆有效inference trace，含回合交界尾端 |
| 完整sensor→command wall（active內） | 37.512 | 54.129 | 依command sim stamp落在active事件窗口，2335筆 |

因果clock/domain/ordering覆蓋率100%，invalid traces=0。active窗口與evaluator的收件時刻關窗不同，邊界延後到達的trace數會略不同；逐回合原始metrics及全bag／active重算都交付，未只挑較小值。兩種完整p95都超過50ms，**未達目標，先回報而未調頻率／契約**。各段分位數不可直接相加當作端到端分位數。

source stamp的正向相鄰間距中位數：雙眼30.303Hz、odor50Hz、agent/target pose50Hz、control traces20Hz。cmd_vel同時有policy與reset coordinator發布，bag中有相同clock stamp的零命令；不把合併訊息數宣稱為單一policy控制頻率。

## Rosbag與關閉

- single bag：metadata＋db3，ros2 bag info exit0，44.9MiB、107201messages、13個指定topic皆有資料。
- multi5 bag：metadata＋db3、226234messages，eval metrics5筆；兩個bag SQLite quick_check都為ok，逐檔SHA在交付包。
- `compose stop --timeout 10 policy eval`（SIGINT）耗時0.89s，低於預設10s；未用SIGKILL，索引已寫出。大規模bag仍需另量，不以此保證所有正式錄製關閉時間。
- 所有本次容器已清理，Docker Desktop本身保留；沒有停止其他project。

## 失敗與未跑項目

- 初始Windows／WSL mount失敗已以隔離Windows副本排除，不代表Gazebo失敗。
- 原始recorder exit2、只修CLI後未flush metadata、evaluator numpy.uint64崩潰，皆保留原始log；各自由#38/#41、#39/#40修正，不把這些失敗嘗試算通過。
- colcon test集合未通過（#42），與手動執行的4+2 tests分開報告。
- NOT RUN：直接實體速度讀值／精確清零驗證、#23分布／碰撞一致性、正式Gazebo矩陣、正式訓練或追蹤品質驗收。
- 尚未達標：sensor→command p95<50ms。請PM決定是否需要額外速度觀測、後續效能診斷與停止允許差；本次沒有私改物理／門檻來湊結果。

## 重現與證據

固定main2009798包含兩個局部修正；使用現有CPU Compose override與同一smoke artifact，指定獨立project／ROS_DOMAIN／seed，eval改用evaluation.launch.py record_bag=true。只跑sim/policy/eval，不跑viz或完整matrix。專用env與override、所有命令、bag離線分析程式、raw metrics／traces、build／test／runtime log在交付包。

```sh
# 從指定worktree執行；已有WSL整合可用本機docker，否則使用Windows native副本
# 所有.env內容均為本次明確建立的診斷參數，不讀專案秘密檔
 docker compose --project-name flytrack-issue22 --env-file issue22.env \
  -f compose.yaml -f compose.cpu.yaml -f compose.issue22.yaml --profile sim up -d sim policy eval
# 等待指定5回合episode資料後，先關policy/eval，再關sim
 docker compose --project-name flytrack-issue22 --env-file issue22.env \
  -f compose.yaml -f compose.cpu.yaml -f compose.issue22.yaml --profile sim stop --timeout 10 policy eval
```

[第 22 項初測包](https://api.github.com/repos/Nues0913/Drosophila_Tracking_System/releases/assets/655138764) 與 SHA-256 已收錄於 [explore-4](https://github.com/Nues0913/Drosophila_Tracking_System/releases/tag/explore-4)。這是部署驗證產物。延遲數據也回應第 15 項的要求。

## colcon 的 Python 測試收集（#42）

ROS Python 套件以 `extras_require={"test": ["pytest"]}` 宣告測試工具，讓 colcon 選用 pytest。
Lyrical 映像中的新版 setuptools 已不接受 `tests_require`；只加這個舊參數仍會落回 unittest，
造成既有 pytest 函式未被收集，且 Python 3.14 在沒有 unittest 時回傳 5。

各套件的 `setup.cfg` 固定本地 testpaths，避免 pytest 向上找到專案根目錄的設定後誤跑核心測試。
`flytrack_eval` 收集 `test/` 的 4 項延遲測試；後續 #47 的 `flytrack_world` 收集 5 項取消回呼測試，
#50 的 `flytrack_policy` 收集 4 項 profiler／callback 測試，兩者均已分別通過部署映像內的 colcon 驗證。
需要 artifact 的真值隔離檢查仍以 `launch_test` 獨立執行，不混進無 artifact 的預設測試集合。

在 #42 最初修正時，實際 Lyrical／Python 3.14 映像內重新 build 後，普通 `colcon test --return-code-on-test-failure`
回傳 0，`colcon test-result --verbose` 為 **4 tests、0 errors、0 failures、0 skipped**。
另只在臨時容器副本將預期延遲 5 ms 改為 6 ms，確認相同指令回傳 1，結果列出 3 個失敗；
此負向驗證沒有修改提交的測試，證明失敗會傳回，而非忽略所有非零狀態。

## 2026-10-19：#22 第 3b 階段，4070 GPU 推論比較

依 PM 在 #22 的 Decision，沿用首輪相同五個環境種子 1650000200–1650000204、
舊 VO smoke artifact（model card SHA `7ccff60ad0620b4ec5275eba48f1d8a8aece59d6b73a8594d93fdd69360f5fdc`）、
感測契約與頻率。只將 policy 改用 GPU 推論；sim/eval 仍用首輪 CPU 映像及軟體渲染。
Python 維持 3.14.4，torch 維持 2.9.1，改裝官方 cu126 wheel 及其相依套件；
容器 CUDA 12.6、RTX 4070 Laptop、ROS device 參數為 `cuda`，實際 CUDA tensor 運算通過。
衍生映像 `flytrack-ros:issue22-gpu-cu126` 的 ID 為
`sha256:792f9b3d4f09717020c33268ce379ff29a250cc81906d6d3881e3908a4aca39c`。

| 指標（wall time，ms） | 首輪 CPU | 第 3b GPU |
| --- | ---: | ---: |
| sensor-to-command p50 | 37.54 | 38.32 |
| sensor-to-command p95 | 55.62 | 56.46 |
| active 窗口 sensor-to-command p95 | 54.13 | 55.09 |
| inference p50 | 17.02 | 18.07 |
| inference p95 | 24.76 | 24.19 |

GPU 全 bag 有 2355 筆有效推論 trace，無 invalid，coverage 100%；active 窗口有 2340 筆。
分位數由各自原始 trace 整體重算，沒有平均各回合 p95，也沒有相加各階段 p95。
五回合均 valid（invalid 0/5）、truth coverage 均 100%，沒有使用上一回合的 source sample，
inactive 期間沒有新的左右眼／氣味 source stamp。兩輪只有各一次量測，不能據此判斷 GPU
穩定變慢或解釋瓶頸；本次 GPU 沒有使端到端 p95 降至 50 ms 以下，G3 延遲項目仍未達成。
依 PM Decision，後續指標或頻率由 #20 決定，本次沒有修改契約、控制頻率或模型。

首次三路有效命令在 active 後 **453／47／48／48／49 ms**（simulation clock），均小於 1 秒。
CPU 首輪為 414／52／47／51／48 ms；兩輪都只有第一回合較慢，符合冷啟動現象。
GPU 第一筆命令從最後一路輸入抵達至發布耗時 251.52 ms（wall），後四回合為 22.32–35.08 ms。
尚未用 profiler 分離載入、CUDA 初始化或其他排程成本，不將「暖機」當成已驗證的唯一原因。

GPU bag 為 193228 筆訊息、13 個指定 topic 齊全，metadata/db3 完整；ros2 bag info exit0，
SQLite quick_check=ok。policy/eval SIGINT 停止 1.02 秒（timeout 10），沒有強制 kill；本次容器已移除。
[第 22 項 GPU 驗證包](https://api.github.com/repos/Nues0913/Drosophila_Tracking_System/releases/assets/655169245) 包含 bag、逐回合／逐 trace、分析程式、映像與設定、
CPU 比較摘要、#42 的正常／負向 colcon 驗證 log，以及取消回呼警告的重現輸出。
交付位於 release `explore-4`，附同名 SHA-256 檔。

另依 #49 在固定 artifact／bag 上完成一次獨立的 CPU／CUDA policy 短回放 profiler 診斷；
結果與限制見 [#49 replay 報告](ros_policy_replay_profile_2026-10-19.md)。其 sidecar trace 狀態
與 reset 清除 pending 欄位格式見 [profiler sidecar 說明](policy_profiler_sidecar.md)。
該診斷不回填本節原始 trace，也不代表 G3 通過。

另補首輪 log 的 `target SetEntityPose failed: NoneType.success`：真正 rclpy.Future 的最小重現顯示，
inactive 路徑先 cancel、後清 pending 會讓完成回呼讀到 None 並記錄錯誤；先 detach pending 再 cancel
則沒有訊息。這定位到取消回呼的誤報路徑，不能由該行直接推斷 Gazebo SetPose 服務失敗。
本次未修改此 production 路徑；原始證據包與 SHA 保持不變。


## 2026-10-19：離線診斷與預設關閉的 profiler（#48、#50）

[#48 的同時鐘診斷報告](ros_latency_diagnostic_2026-10-19.md) 與
`scripts/diagnostics/analyze_ros_latency_bag.py` 已合併。每筆命令先驗證全部有效 contributing samples 的時鐘與因果順序，再選最舊來源分段；4,707 筆原始資料與統計經 PM 獨立核對一致。這是既有資料的離線診斷，完整端到端 50 ms 門檻仍未通過。

#50 已合併預設關閉的 ROS policy profiler：以 `profiler_enabled` 和 `profiler_output_path` 明確啟用 JSONL sidecar；以 run／command／sensor-header 身分關聯 callback 與 tick 區段，未發出 ControlTrace 的錯誤命令標記 `null/not_emitted`。PM 在部署映像內重新 build 並以 colcon 驗證 4 項測試通過、無 skip；普通 pytest 入口的分析 5 項與 profiler／既有 watchdog 目標測試 2 項也通過。

實際回放由原 DRI 在 [#49](https://github.com/Nues0913/Drosophila_Tracking_System/issues/49) 執行，固定 main `1563a93`，同一 4070 的 CPU／GPU 各一組 profile-off/on，兩組分別約 379 秒，符合各 10 分鐘、總回放 20 分鐘的上限。[#51 回放報告](ros_policy_replay_profile_2026-10-19.md) 與離線重算工具已合併為 `0f795c4`，#49 完成本次診斷驗收。原始證據放在 release `explore-4`；PM 重新下載確認原始包與全部 18 個 manifest 雜湊，並以獨立分析比對 54 個分位數及相應 cohort／callback 數一致。

回放保留 cold start、CUDA 掉落的 sensor callbacks 與 reset 前 73–74 筆 trace 缺口。off/on 處理時間只是一個配對的觀察，固定排程的 case elapsed 不能單獨估計 probe overhead；publish→callback 等待含 DDS 與排程，不能當成純 executor 等待。原 bag 的 monotonic 不與新執行相減，也不以回放結果宣稱原 G3 通過。

[#52](https://github.com/Nues0913/Drosophila_Tracking_System/issues/52) 已由 #53 合併為 `388d481` 並結案。[Sidecar schema2](policy_profiler_sidecar.md) 區分 pending、publisher_called 與 not_submitted，另記 reset 丟棄的 sequence／數量／原因；publisher_called 只表示本機 publisher 呼叫，不保證外部 subscriber 收到。歷史 emitted 不重新解讀，也不回填舊 trace 缺口。PM 在短 ROS 容器重新 build，部署 Python 的 colcon 收集 10 項、全部通過且無 skip；獨立新舊 tracer 的序列化發布／pending 對照與實際 node callback 探針確認既有發布、timeout、reset 行為一致。

camera hex-eye 投影的等價優化列為下一份設計提案，尚未批准實作或新增回放。PM 本次只做離線重算、短 CPU 容器重現與覆核，未執行 GPU replay、Gazebo 或正式訓練。

## 2026-11-08：G1 試跑（2060）與 G0b（#88）

**G1**：PM 在使用者的 RTX 2060 主機上執行（i7-9700，8 緒，`--cpu` 時用軟體渲染）。
- **版本**：main `c339c0c`，ROS 映像 `c877bc6351a3`。
- **結果**：50 回合全部 valid，每回合的 `target_motion` 和環境 seed 都正確（[#88 6718765936](https://github.com/Nues0913/Drosophila_Tracking_System/issues/88#issuecomment-6718765936)）。
- **兩個問題**：
  - **policy 只有 3–11 Hz**。torch 預設開滿所有核心，和 llvmpipe 搶 CPU。離線量，VO-late 單執行緒的推論 p50 是 25.6 ms。
  - **超過 99% 的命令沒有感測時間**。policy 用單執行緒 executor，每一輪每個 subscription 只取一則訊息。這台主機每秒大約只跑得了 20 輪，timing 卻每秒進來約 105 則，KEEP_LAST 的佇列大多被覆蓋。把期限放寬到 5 秒也只對上約 1%，所以不是晚到（[診斷 6718924373](https://github.com/Nues0913/Drosophila_Tracking_System/issues/88#issuecomment-6718924373)）。
- **證據**：release `formal-v1` 的 `gazebo_g1_2060.tar.gz` 和 `gazebo_g1_2060_diag.tar.gz`。

**G0b**：這次的修正，控制路徑的數學、感測頻率、世界和材質都不變。
- **policy 的執行緒數**：compose 的 `POLICY_TORCH_THREADS`，預設 1，同時設 `OMP_NUM_THREADS` 和 `MKL_NUM_THREADS`。orchestrator 用 `--policy-threads` 設定。
- **policy 的 device**：`POLICY_DEVICE`，預設 cpu。`--policy-device cuda` 時會加上 `compose.policy-gpu.yaml`，但 ROS 映像要用 CUDA 版 torch 建置。
- **計時的對應**：evaluator 自己訂閱 `/fly/sensor_timing`，以（sensor, stamp）為鍵，補齊 policy 沒有對上的樣本。
  - forward→received 超過 2 秒或是負的，就不採用；每回合開始時清空快取。
  - 每回合記錄補齊的筆數 `causal_wall_evaluator_filled_samples`。
- **manifest**：記錄 `policy_torch_threads`、`policy_device`、`cpu_rendering`。

**驗證**（2060，`--cpu`，seed 0，curved 的 V 和 VO-late，normal 和 occlusion，各 2 回合）：

| 格子 | 實際推論頻率 | 推論 p50 | 有感測時間的命令 | sensor→command p50／p95 |
| --- | --- | --- | --- | --- |
| V normal | 19.3 Hz | 31 ms | 1424/1424 | 130／150 ms |
| V occlusion | 19.9 Hz | 25–28 ms | 2388/2388 | 56／135 ms |
| VO-late normal | 19.4 Hz | 29 ms | 1682/1682 | 118／130 ms |
| VO-late occlusion | 19.3 Hz | 29 ms | 1581/1581 | 117／130 ms |

- 四格合併，sensor→command 的 p50 是 118 ms、p95 是 139 ms。
- 在這台主機上，G3 的 50 ms 沒有達到。這個結論現在是實際量到的，不再是推估。

## 2026-11-09：兩台主機的 G1 範圍與 G2 派工（#88）

**頻率的定義**（[G2 Decision 6743008783](https://github.com/Nues0913/Drosophila_Tracking_System/issues/88#issuecomment-6743008783)）
- 每格的推論頻率 = `inference_wall_samples` 總和 ÷ `measured_duration_s` 總和，單位是模擬秒。
- 上一節 G0b 驗證表用的是「`control_traces` 筆數 ÷ 模擬秒」。2060 上有 2–4% 的推論沒有留下 trace，所以數字偏低。
- 照新定義重算 G0b 驗證那四格：V normal 19.8、V occlusion 19.9、VO-late normal 19.8、VO-late occlusion 19.8 Hz。
- 「trace 筆數 ÷ 推論次數」另外列為紀錄項目。

**evaluator 補齊計時的限制**：只補 trace 處理當下已經收到的 timing，比 trace 晚到的 timing 不會回填。補齊的筆數記在每回合的 `causal_wall_evaluator_filled_samples`。4070 上每格都是 0，因為 policy 自己就對上了；2060 上 V、VO-late、RS 有補到。

**G1 範圍**：main `4a537af`。seed 0；normal 和 occlusion；curved 和 wander；每格 2 回合；`--cpu`、policy 1 執行緒；另外加跑事後 GRU，以及 VO-late curved 的 GPU 渲染（policy 仍在 CPU）。

| 主機 | ROS 映像 | 回合 | 頻率 | 計時 | sensor→command p95 |
| --- | --- | --- | --- | --- | --- |
| 2060（i7-9700，8 緒；PM） | `7e744c4e8989` | 52/52 valid | 19.6–19.9 Hz | 100% | GRU 55–57、VO 68–79、V 82–95、RS 116–125、VO-late 129–130 ms |
| 4070 Laptop（i7-13700HX，24 緒，WSL2） | `f61921e3c157` | 52/52 valid | 19.5–19.9 Hz | 100% | GRU 48、VO 50.4–50.5、V 50.7–50.9、RS 52.0–52.6、VO-late 52.9–53.5 ms |

- **證據**：release `formal-v1` 的兩個包，PM 都重新算過：
  - `gazebo_g1_2060_g0b.tar.gz`，SHA-256 `0d965346…`；
  - `gazebo_g1_4070_g0b.tar.gz`，SHA-256 `eb470253…`。
- **2060 的延遲跟主機有關**：VO-late 在 2060 上比 VO 多約 70 ms，在 4070 上只多約 3 ms。
- **GPU 渲染在兩台主機上都沒有改善延遲**，所以 G2 一律用 `--cpu`。
- **4070 在 WSL 裡沒有 Docker 整合**：
  - 改用 `scripts/docker-shim.sh` 把指令轉給 Windows 的 docker.exe；這個腳本在 4070 的證據包 `gazebo_g1_4070_g0b.tar.gz` 的 `scripts/` 裡，不在 repo；
  - Compose 的 `--env-file` 要指向 C: 上的空檔；
  - orchestrator 和 compose 檔都沒有改。
- 每格只有 2 回合，這些延遲數字是工程紀錄，不是 G3 的判定。

**G2 派工**（[Decision 6743008783](https://github.com/Nues0913/Drosophila_Tracking_System/issues/88#issuecomment-6743008783)）
- **版本**：固定 main `4a537af`。
- **工具包**：release `formal-v1` 的 `gazebo_g2_kit.tar.gz`，裡面有：
  - `run_g2.sh`；
  - 區塊核對 `g2_block_check.py`；
  - 30 張 card 的 SHA 清單，已和 F3、#85 的評估紀錄比對過。
- **區塊**：一個區塊是「一個訓練 seed × 一種目標運動」，所以配對比較不跨主機。
  - 4070 跑 curved seed 0–2、wander seed 0–1；
  - 4060 先跑 G1 範圍，通過後跑其餘區塊；
  - 事後 GRU 排在最後。
- **停止規則**：每個區塊跑完都會自動核對，任何一格低於 18 Hz、計時低於 95%，或有回合 invalid，就停下來，不重跑。
- **G3 延遲的判定**（在資料出來之前固定）：
  - 參考主機是 4070；
  - 每個變體取 curved normal 的所有有計時命令，合併後算 p95，≤ 50 ms 才算通過；
  - 其他主機、其他情境和 wander 只報告，不用來判定。
- **彙總**：PR #101 的四份設定，加上 `scripts/summarize_gazebo_runtime.py`。

**G2 暫停**（[#88 Decision 6744333249](https://github.com/Nues0913/Drosophila_Tracking_System/issues/88#issuecomment-6744333249)）：派工後，PM 量到 Gazebo 的視覺輸入和 2D 明暗相反，逐幀相關 −0.97。修正 G0c 已合併（PR #102，main `a58b7b2`；平光材質，見 [gazebo_consistency.md](gazebo_consistency.md)）。2060 重跑的 G1 範圍，行為和 2D 一致，見該文件；4070、4060 的 G1 範圍通過後重新開跑 G2。

## 2026-11-17：相機取樣核（#111 G0e）

policy node 新增參數 `vision_kernel`，預設是 `subrays`：用和 2D ray cast 相同的 7 條子射線，在相機像素上做雙線性內插。舊的完整高斯核保留為 `gaussian`，用來重現 G0e 之前的 Gazebo 執行（formal-v1 的 G2）。原因、驗收和 G1 範圍見 [gazebo_consistency.md](gazebo_consistency.md) 的 G0e 一節。

怎麼設：

- 正式矩陣：`python scripts/run_gazebo_matrix.py ... --vision-kernel gaussian` 重現 G2；不加就是 `subrays`。這個值透過環境變數 `POLICY_VISION_KERNEL` 傳給 `compose.yaml` 的 policy 指令，並寫進 `gazebo_matrix_manifest.json` 的 `policy_vision_kernel`。
- 直接用 Compose：`POLICY_VISION_KERNEL=gaussian docker compose --profile sim up`。
- 從 bag 匯出：`scripts/diagnostics/gazebo_consistency_export.py BAG CONTRACT OUT.npz gaussian`。第 4 個參數預設是 `subrays`；重新匯出 G0c／G2 的舊 bag 時要寫 `gaussian`，才會得到當時 policy 收到的輸入。匯出檔記有 `vision_kernel`，`gazebo_consistency_compare.py` 會把它印出來並寫進輸出（G0e 之前的匯出檔沒有這個欄位，記成 `null`）。

## 2026-11-17：Gazebo contact 核對（#116 G0f）

`world.launch.py` 新增 `contact_check`，預設 `false`；正式世界、模型、topic 和 bag 的預設 topic 都不變。設成 `true` 時：

- launch 會另外寫一份衍生世界：把 agent 模型直接內嵌進去，每個 collision 加一個 contact sensor（body、兩個輪子、caster），並載入 `gz-sim-contact-system`。
- bridge 把 `/model/agent/contact/<link>` 轉成 ROS 的 `/sim/contact/<link>`。
- `contact_monitor` 去掉和地板的接觸（輪子和 caster 一直貼地），其餘的接觸以 JSON 發到 `/sim/contact_events`，時間是模擬時鐘。

Compose 以 `CONTACT_CHECK` 和 `EPISODE_SECONDS` 傳入，預設值和 launch 相同。

工具都在 `scripts/diagnostics/`：

- `contact_probe_driver.py`：不跑 policy，用腳本控制刻意碰撞，全程定速、不煞車。
- `contact_check_export.py`：在 ROS 映像裡把 bag 轉成 JSON。
- `contact_check_analyze.py`：每個回合算 contact、幾何旗標、幾何條件第一次成立的 pose 樣本三者的時間差，以及第一次接觸時的入射角和俯仰角。

4070 的結果（程式 `81d8b3a`，映像 `sha256:9439c1833779…`）：

| 組別 | 回合 | 幾何旗標 | 旗標之前就有 contact | contact − 旗標 | contact − 幾何條件成立 |
| --- | --- | --- | --- | --- | --- |
| (a) V seed 0，curved normal，G2 的環境 seed 1700000000 | 20 | 0 | 0 | — | — |
| (b) 撞牆，四面牆，入射角 0°–80°，車身水平 | 27 | 27 | 27 | −61 到 −4 ms（中位數 −32 ms） | −18 到 +1 ms（中位數 −9 ms） |
| (b) 撞目標：追目標 8 次，撞牆途中撞到 1 次 | 9 | 7 | 9 | −57.0 到 −0.04 s | — |

- **(a)**：20 個回合都沒有碰撞，也沒有任何 contact；policy 離目標最近 0.665 m，12/20 成功。
- **撞牆**：每次都是 contact 先到。和幾何條件第一次成立的 pose 樣本相比，差距在一個 pose 週期（20 ms）內；旗標本身還要再等 20 Hz 的 tick。幾何判定在時間上沒有落後實際接觸，只差在取樣。
- **撞目標**：agent 一碰到目標，物理引擎就讓兩者的中心距離停在 0.3294–0.3349 m，正好在判定門檻 0.33 m 上下。所以旗標要等某次取樣剛好 ≤ 0.33 才會觸發，晚了 5.7–57 秒；有 2 個回合到 120 秒結束都沒有觸發（之前已經接觸 108 秒）。撞牆途中正面撞到目標的那一次，旗標只晚 40 ms。這是**幾何旗標晚於實際接觸**的情況，依 #116 的驗收規則，交給 PM 判斷。
- **煞車會讓車身前傾**：agent 只要減速，車身就往前傾約 35°，前緣貼地（重心正好在輪軸上方，只有後方有 caster）。前傾後車身頂緣離中心最遠約 0.21 m，比判定半徑 0.18 m 大。policy 執行時這只發生在回合之間，下一回合的傳送會扶正：G0e 的 policy bag 和 (a) 的回合內，俯仰角都 ≤ 0.07°。(b) 的控制腳本因此全程不煞車；早期用「先開到起始點再轉向」的煙霧測試，會在起始點煞車而前傾，contact 比旗標早 0.4–0.9 s，那幾次沒有算進結果。
