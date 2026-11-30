# RiEMann Pick 權重量化評估計劃（Isaac Sim）

> 建立日期：2026-11-30。延續 `place_p_cloud_plan.md` 的 Isaac Sim 資料管線（§8 Phase 3、§16 Plane）。
> 資料生成在有 Isaac Sim 的機器（`isaac-python`）上做；推論與訓練在 pixi 訓練機上做。

## 0. 目標

已訓練完成的四組權重：

| 權重 | 訓練資料 | 目前能否量化測試 |
|---|---|---|
| `experiments/mug/place/` | Sim `data/mug/place/demo.npz` | 可以，`eval_place.py` + `data/mug/place/eval/`（100 筆 GT） |
| `experiments/plane/place/` | Sim `data/plane/place/demo.npz` | 可以，`data/plane/place/eval/`（100 筆 GT） |
| `experiments/mug/pick/` | **真實** `data/mug/pick/demo.npz` | **不行**，真實測試檔只有 `xyz/rgb` |
| `experiments/plane/pick/` | **真實** `data/plane/pick/demo.npz` | **不行**，同上 |

本計劃要讓兩組 pick 權重可以用 Isaac Sim 產生、帶 GT 的評估集做量化測試，並且分開兩件事：

- **A. 跨域測試（主要目標）**：用真實資料訓練的權重，直接在 Sim pick 評估集上測。
- **B. 同域基準（對照組）**：用 Sim pick demo 訓練一組權重，在同一份 Sim 評估集上測。

A 和 B 的差距就是 sim→real domain gap 造成的損失。只看 A 無法判斷誤差是模型能力不足還是資料差異造成的。

## 1. 現況與已發現的問題

### 1.1 Mug：`data/mug_sim/pick` 已存在，但標籤慣例和真實資料相差 180°（必須修正）

2026-11-30 實測。在 demo 最後一幀，把杯口附近點雲轉到標籤座標系，計算杯子點的中心：

| 資料 | 杯子中心在標籤座標系的位置 | 標籤 z 軸 |
|---|---|---|
| 真實 `data/mug/pick`（第 7 條除外，9 條） | `y ≈ −0.026 ~ −0.044`，**−y 方向** | 朝下（接近方向），和 Sim 相同 |
| Sim `data/mug_sim/pick`（10 條） | `y ≈ +0.036`，**+y 方向** | 朝下 |

也就是說，Sim 的抓取位姿等於真實慣例繞接近軸（z）轉 180°。真實資料 9 條都一致在 −y，表示真實資料有固定慣例，不是隨機翻轉。

- 原因：`geometry.mug_T_MG` 的 `y = -e`（`e` 從杯心指向杯緣），所以杯心在 +y。`gen_mug_sim.run_pick` 先試 `flip=False`，IK 失敗才換 `flip=True`。
- 影響：
  - 真實權重在現有 Sim 評估集上的旋轉誤差會出現約 180° 的系統偏差。
  - 用現有 Sim demo 訓練的 B 組權重，會學到和真實權重相反的慣例，A/B 無法直接比較。
- 其他項目一致：抓取高度（標籤 z 方向到杯子點的中心距離 ≈ 1.6–1.7 cm）、最後一幀殘餘旋轉（真實 3–21°，Sim 2–20°）、`|t|` 遞減（真實 0.26–0.39 → 0.11–0.22 m，Sim 0.29–0.36 → 0.13–0.21 m）。

### 1.2 Plane：沒有 Sim pick 資料

`gen_plane_sim.py` 只做 place。`geometry.plane_T_PG` 是為 place 設計的夾取位姿（機翼後緣再往後 3 cm 的機身上，由上往下夾），**沒有和真實 `data/plane/pick` 的標籤對齊過**。

2026-11-30 初步實測真實 `data/plane/pick/demo.npz` 最後一幀：

- 標籤 z 軸朝下，最後一幀殘餘旋轉 1–14°。
- 機身大致沿標籤 **±x** 方向，和 `plane_T_PG` 一致：其 x 軸沿機身，y 軸橫跨機身。
- 桌面在標籤 z = +0.019 ~ +0.030 m 處，也就是 TCP 約在桌面上方 2.2 cm，接近機身軸高度（`fus_r = 0.022`），和 `plane_T_PG` 一致。
- **尚未確認**：
  - 機頭在標籤 +x 還是 −x。
  - 夾取點沿機身的位置，是機翼中央還是機翼後方。用藍色篩選時桌面也被選進來，用顏色量不準，需要依 §2.2 步驟 1 重新量測。
- 軌跡統計和 mug 不同：
  - 起點 `|t|` 為 0.37–0.59 m，mug 是 0.26–0.39 m。
  - 終點 `|t|` 為 0.04–0.19 m，mug 是 0.11–0.22 m。
  - 起點旋轉 8–78°。
- 真實 plane 的評估檔（`training.npz` 等）在 (0.69, 0) 有一個 mug rack，但 `demo.npz` 裡沒有。

### 1.3 夾爪對稱性

平行夾爪繞接近軸轉 180° 在物理上等價。即使慣例統一，評估時仍要同時報告：

- `rot`：原始旋轉誤差。
- `rot_sym`：`min(rot(R, R_gt), rot(R, R_gt · Rz(π)))`，也就是對稱旋轉誤差。

兩者差很多時，代表模型預測到了另一個等價的夾取方向。這不算失敗，但要記錄下來。

## 2. Isaac Sim 端工作（`isaac-python`）

### 2.1 Mug：重新產生 `data/mug_sim/pick`，使用真實慣例

1. **修改 `scripts/data_gen/gen_mug_sim.py` 的 `run_pick`**：
   - 固定使用真實慣例，也就是杯心在標籤 −y，對應 `mug_T_MG(m, flip=True)`。改完要用 §2.3 的檢查確認。
   - IK 失敗時 `raise Reject("ik_flip")`，換 seed 重來，**不要**改用另一個 flip，否則同一份資料內慣例會混雜。
   - 加一個常數，例如 `PICK_FLIP = True`，並在 docstring 註明「對齊 `data/mug/pick`：杯心在標籤 −y」。
   - `run_place` 用的夾取不受影響（place 的標籤是 `T_peg`），不用改。
2. **檢查 `geometry.mug_T_MG` 的 TCP 深度與徑向位置**：真實資料的杯子點中心在標籤 x 方向約 0 ~ +0.011 m，Sim 約 0。差距在 1 cm 以內，不調整，只記錄。
3. **重新產生**（舊資料先改名保留，用來比對）：
   ```bash
   mv data/mug_sim/pick data/mug_sim/pick_flip_old
   isaac-python scripts/data_gen/gen_mug_sim.py --task pick --out data/mug_sim/pick
   python scripts/data_gen/validate_npz.py data/mug_sim/pick/*.npz data/mug_sim/pick/eval/*/*.npz
   python scripts/data_gen/plot_npz.py data/mug_sim/pick/demo.npz --out /tmp/mug_sim_pick_demo.png
   python scripts/data_gen/plot_npz.py data/mug_sim/pick/eval/newpose/seed_00.npz --out /tmp/mug_sim_pick_np.png
   ```
4. **驗收**：
   - 驗證器 0 FAIL。
   - §2.3 的慣例檢查：demo 10 條全部「杯心在 −y」，100 筆 eval 也全部在 −y。
   - `gen_log.json` 記錄 `ik_flip` 被拒絕的次數。若拒絕率太高，例如超過 50%，再考慮調整擺放的 yaw 範圍，不要放寬慣例。

### 2.2 Plane：新增 Sim pick 資料 `data/plane_sim/pick`

1. **量測真實 plane pick 的夾取慣例**（先做，結果寫進 §6 執行紀錄）：
   - 用 `plot_npz.py` 或 Open3D 檢視 `data/plane/pick/demo.npz` 數條軌跡的最後一幀，並把 `seg_center/axes` 畫成座標軸。
   - 用幾何方式分割飛機，不要用顏色，因為桌面也偏藍：只取標籤座標系 `z < +0.010`（高於桌面）的點，再取最大連通塊。
   - 量出：
     - (a) 機頭在標籤 +x 或 −x。
     - (b) TCP 沿機身到機翼中心的距離（帶正負號）。
     - (c) TCP 高度相對機身頂面的位置。
     - (d) 10 條之間的變異，用來決定沿機身的隨機範圍。
   - 若 10 條的 (a) 不一致，代表真實資料沒有固定慣例，評估只能用 `rot_sym`，並在紀錄中註明。
2. **`geometry.py` 新增 `plane_T_PG_pick(p, dx=0.0)`**：
   - 依步驟 1 的結果設定位置與方向。
   - 保留 `plane_T_PG` 給 place 使用，不要改它，否則已產生的 `data/plane/place` 會和程式不一致。
3. **`gen_plane_sim.py` 加 `--task {pick,place}`**，預設 `place` 以保持現有指令相容：
   - pick 的 `sample_layout`：
     - 桌上只放飛機，不放架子。架子用 `sc.park_all()` 移出視野，因為真實 plane pick demo 沒有架子。
     - training / newpose 的位置與 yaw 範圍沿用 place 的 plane 範圍。
     - instance 用 `plane_b`。
     - distracting 用 YCB 物件，數量 2–4 個。
     - **選做**：在 distracting / all 加一個 mug rack，位置約 (0.69, 0)，模擬真實評估檔的情況。要做的話放在獨立 setting `distracting_rack`，不要改變現有五種設定的定義。
   - 新增 `run_pick`，比照 `gen_mug_sim.run_pick`：
     - 從 `T_start` 用 min-jerk 接近到 `T_end`（pre-grasp），取 20 幀。
     - 軌跡參數改用 plane 自己的常數，依 §1.2 的實測：`PLANE_PRE_GRASP = (0.04, 0.19)`、`PLANE_START_DIST`（使起點 `|t|` 落在 0.37–0.59 m）、`PLANE_START_ROT = (8, 78)`、`PLANE_PRE_GRASP_ROT = (1, 14)`。
     - 慣例固定，IK 失敗就 `Reject`，原則和 §2.1 相同。
   - `write_eval` 的 pick 版：
     - key 和 mug pick 相同：`xyz, rgb, seg_center, axes, ee_pose, seed, plane_key, T_plane`。
     - 沒有 `T_shelf`，也沒有 `ee_target_*` / `grasp_in_ee`。`eval_place.py` 用 `grasp_in_ee` 是否存在來判斷要不要算 EE target，所以不能寫入這兩個 key。
   - `check_capture` 在 pick 模式只檢查 plane；`LABEL_SEEN` 檢查照舊。
4. **產生與驗證**：
   ```bash
   isaac-python scripts/data_gen/gen_plane_sim.py --task pick --out data/plane_sim/pick
   python scripts/data_gen/validate_npz.py data/plane_sim/pick/*.npz data/plane_sim/pick/eval/*/*.npz
   python scripts/data_gen/plot_npz.py data/plane_sim/pick/demo.npz --out /tmp/plane_sim_pick_demo.png
   ```
   若 `validate_npz.py` 有針對 place 或 mug 的檢查，例如需要 `T_rack`，要讓它依檔案內的 key 判斷，不要針對 plane pick 跳過所有檢查。
5. **驗收**：
   - 驗證器 0 FAIL。
   - §2.3 的慣例檢查和真實 plane pick 一致：機頭方向和 TCP 沿機身位置都在真實資料的範圍內。
   - 軌跡統計（起點/終點 `|t|`、殘餘旋轉）落在 §1.2 的範圍內。
   - 渲染色：飛機每類的中位數和 `place_p_cloud_plan.md` §16 一致，因為兩者共用同一個場景與 albedo。

### 2.3 慣例檢查腳本 `scripts/data_gen/check_label_convention.py`（numpy only）

把 2026-11-30 的手動檢查寫成腳本，兩邊環境都能跑：

```bash
python scripts/data_gen/check_label_convention.py data/mug/pick/demo.npz data/mug_sim/pick/demo.npz --object mug
python scripts/data_gen/check_label_convention.py data/plane/pick/demo.npz data/plane_sim/pick/demo.npz --object plane
```

- demo 檔：取每條軌跡第 20 幀，跳過 `seg_center == 0` 的退化軌跡（真實 mug 第 7 條）。
- 把點轉到標籤座標系 `L = (xyz − c) @ R`，其中 `R = axes.reshape(3,3).T`；只取 `z ∈ (−0.05, z_table)` 且水平距離小於 r 的點。
- 報告每條軌跡的：
  - 物體點中心 (x, y, z)。
  - 主方向（PCA）。
  - 桌面在標籤 z 的高度。
  - 起點/終點 `|t|` 與旋轉。
- 比較兩個檔案，若中心 y 的正負號不同，或主方向夾角超過 30°，就印出 FAIL 並 `exit 1`。
- eval 檔是世界座標的單一場景：一樣用 `seg_center/axes` 轉換，只報告不比對；或加 `--ref` 參數，用 demo 的統計來比對。

### 2.4 選做：Pick 閉環測試

`place_p_cloud_plan.md` §15.3 第 6 點寫明「Pick 閉環未做」。若要報告成功率而不只是姿態誤差：

- 新增 `closed_loop_pick.py`：讀 `eval_predictions.npz`，在 Isaac 中用夾爪實際閉合並抬起。這需要關節驅動與摩擦，現在的管線只做運動學。
- 成功判定：抬高 10 cm 後，物體仍在兩指之間。
- 工作量大，優先度排在 §3 之後。

## 3. 訓練機端工作（pixi）

### 3.1 擴充 `scripts/testing/eval_place.py`（或改名為 `eval_sim.py`，舊名保留為轉呼叫）

1. **權重與資料分開指定**：
   - 新增 `-weights_exp`，預設等於 `-exp_name`。
   - `load_policies(args.weights_exp, args.pick_or_place)` 載入權重；資料從 `data/{exp_name}/{task}/eval` 讀。
   - 例如：`-exp_name mug_sim -weights_exp mug -pick_or_place pick` 代表用真實 mug 權重測 Sim 資料。
2. **新增誤差欄位**：
   - `rot_sym`：§1.3 的對稱旋轉誤差。
   - 成功率：例如 `pos < 2 cm 且 rot_sym < 15°`；門檻寫成參數。
   - 中位數，以及 25/75 百分位，因為 20 筆的平均容易被單一失敗拉高。
3. **輸出**：
   - 寫到 `experiments/{weights_exp}/{task}/eval_{exp_name}.json`，內容包含每筆 seed 的誤差和每個 setting 的統計。
   - `eval_predictions.npz` 的檔名也加上資料名稱，避免 A 組和 B 組互相覆蓋。
4. **前處理一致性**：
   - `predict` 一律套用 `downsample_table`。Sim 的桌面是合成的，顏色就是硬編碼的桌面 RGB，所以會被全部移除，網路只看到物體。
   - 真實 plane pick 的網路輸入約 76% 是桌面點，Sim 輸入幾乎沒有桌面點。這是 plane 跨域測試的已知 domain gap，結果中要註明。
   - **選做**：加 `-keep_table_ratio`，在 Sim 輸入中保留部分桌面點，用來測試這個 gap 的影響。

### 3.2 新增 config 與訓練 B 組權重

```bash
# config/mug_sim/pick/config.json 已存在（mug pick 的副本）
mkdir -p config/plane_sim/pick && cp config/plane/pick/config.json config/plane_sim/pick/config.json   # mani.exp_name 改成 plane_sim
pixi run train mug_sim pick
pixi run train plane_sim pick
```

- 原始的 `mug/pick` 權重訓練時是否排除了第 7 條退化軌跡？要確認並記錄。B 組的 Sim demo 沒有這個問題。
- 訓練完成後，在 `CLAUDE.md` 的 config 清單加上 `plane_sim/pick`。

### 3.3 評估矩陣

| # | 權重 | 評估資料 | 指令 | 意義 |
|---|---|---|---|---|
| A1 | `mug/pick`（真實） | `mug_sim/pick` | `eval_place.py -exp_name mug_sim -weights_exp mug -pick_or_place pick` | 跨域：真實 → Sim |
| B1 | `mug_sim/pick` | `mug_sim/pick` | `eval_place.py -exp_name mug_sim -pick_or_place pick` | 同域基準 |
| A2 | `plane/pick`（真實） | `plane_sim/pick` | `eval_place.py -exp_name plane_sim -weights_exp plane -pick_or_place pick` | 跨域 |
| B2 | `plane_sim/pick` | `plane_sim/pick` | `eval_place.py -exp_name plane_sim -pick_or_place pick` | 同域基準 |
| C1 | `mug_sim/pick` | 真實 `mug/pick` 單場景 | `infer.py -exp_name mug -pick_or_place pick ...`，目視 | 選做：反方向 Sim → 真實，只能定性 |

每一組都跑五種 setting（training / newpose / instance / distracting / all），各 20 個 seed。

## 4. 結果報告格式

結果寫在 `experiments/pick_eval_summary.md`，或附在本文件 §6：

| 組 | setting | n | pos 中位數 (cm) | rot 中位數 (°) | rot_sym 中位數 (°) | 成功率 | double geodesic |
|---|---|---|---|---|---|---|---|

- A 和 B 並列。
- A 明顯比 B 差時，先檢查 `rot` 和 `rot_sym` 是否差很多（慣例問題），再檢查 SegNet 的參考點是否落在物體上（`draw_pcd: true` 輸出熱圖）。
- 論文 Table 2 的 double geodesic 可以作為量級參考。

## 5. 執行順序與檔案交接

1. **Isaac 機**：
   - §2.3 寫慣例檢查腳本。
   - §2.1 修改並重新產生 mug_sim/pick。
   - §2.2 步驟 1 量測 plane 慣例，然後實作並產生 plane_sim/pick。
   - 驗證器加慣例檢查，全部通過。
2. **帶到訓練機**：
   ```
   data/mug_sim/pick/{demo,training,newpose,instance,distracting,all}.npz  data/mug_sim/pick/eval/
   data/plane_sim/pick/{demo,training,newpose,instance,distracting,all}.npz data/plane_sim/pick/eval/
   config/plane_sim/pick/  scripts/data_gen/check_label_convention.py
   ```
   `raw/` 不需要帶。
3. **訓練機**：
   - §3.1 擴充評估腳本。
   - 先跑 A1、A2，不用等訓練。
   - §3.2 訓練 B 組，然後跑 B1、B2。
4. **選做**：§2.4 閉環，以及 §3.1 的保留桌面點測試。
5. 把結果和每一步的實際決定寫進 §6。

## 6. 執行紀錄

（待填）
