# FlyTrack V3 的資料、程式和模型來源

此說明適用於 [v3.0.0-research](https://github.com/Nues0913/Drosophila_Tracking_System/releases/tag/v3.0.0-research) 的研究附件。各來源適用各自條款。本頁未替整個專案新增授權。

## MaleCNS v1.0

原始資料由 FlyEM（HHMI Janelia）、University of Cambridge Department of Zoology、MRC Laboratory of Molecular Biology 與 Google Research 合作發布。見 [MaleCNS 下載與授權](https://male-cns.janelia.org/download/) 和 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。

建議引用 Berg, S., Beckett, I. R., Costa, M. 等，2026，*Sexual dimorphism in the complete Drosophila male central nervous system connectome*，[Cell](https://doi.org/10.1016/j.cell.2026.08.015)。

本研究從 v1.0 的註解、神經傳導物質和突觸權重表抽取有向子圖，依原稿做節點篩選、符號與權重處理、感測映射、模型參數訓練及消融。重接線網路、隨機圖與隔離 B 都是研究衍生資料。主線使用原圖 A 的 `v2_cx_lat`。原始檔名、三張表的 SHA-256 與處理假設見[資料來源](https://github.com/Nues0913/Drosophila_Tracking_System/blob/v3.0.0-research/docs/data_sources.md)。分析結論由本專案負責。

## flyvis 與視覺前端

早期視覺使用 [TuragaLab/flyvis v1.2.0](https://github.com/TuragaLab/flyvis/tree/v1.2.0) 的預訓練參數。專案轉換模型並驗證視覺前端，感測映射與中央迴路另有設定。詳見[執行紀錄](https://github.com/Nues0913/Drosophila_Tracking_System/blob/v3.0.0-research/docs/frontend_execution.md)。

建議引用 Lappalainen, J. K. 等，2024，*Connectome-constrained networks predict neural activity across the fly visual system*，[Nature](https://doi.org/10.1038/s41586-024-07939-3)。

以下保留 [flyvis v1.2.0 上游程式授權聲明](https://github.com/TuragaLab/flyvis/blob/v1.2.0/license)。

```text
MIT License

Copyright (c) 2023 Janne K. Lappalainen, Fabian D. Tschopp, Mason McGill, Jakob H. Macke, Srinivas C. Turaga

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
