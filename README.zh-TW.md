# ftlsim — SSD FTL 模擬器

[English](README.md) | **繁體中文**

SSD 不能直接覆寫舊資料。要更新一個 page，它會把新資料寫到別的地方，之後再回頭清理：挑一個 block，把裡面還有用的 page 搬走，再整塊抹除。這些額外搬移的量就叫寫入放大。SSD 韌體裡負責做這些事的部分叫 FTL（Flash Translation Layer）。

ftlsim 是我從零用 C++ 寫的小型 FTL。餵給它一串硬碟寫入紀錄（可以是自己產生的，也可以是真實伺服器錄下來的），它會算出 SSD 實際多寫了多少。我用它來比較不同的清理策略，也用來測試小型機器學習模型能不能比手寫規則更會分冷熱資料。

完整的結果整理成一篇文章：[docs/article.zh-TW.md](docs/article.zh-TW.md)。

## 幾個名詞

- **WAF**（寫入放大倍率）：實際寫進 flash 的量 ÷ 電腦要求寫的量。1.0 最好；2.0 代表每寫一次要付出兩次的代價。
- **GC**（垃圾回收）：就是上面說的清理步驟。`greedy` 挑有效 page 最少的 block；`cost-benefit` 還會偏好資料比較舊的 block。
- **OP**（預留空間）：使用者看不到的備用空間。備用空間越多，GC 越容易找到幾乎空的 block，WAF 就越低。
- **冷熱分離**：很快會被改寫的資料（熱）和放很久不動的資料（冷）分開寫到不同的 block。這樣一個 block 比較容易整塊一起失效，GC 要搬的就少了。

## 功能

- page 層級的位址對應、TRIM、三種 GC 策略（`greedy`、`cost-benefit`、`fifo`）。
- 資料擺放方式（每筆寫入要放到哪裡）：不分冷熱、依寫入次數、[SepBIT](https://www.usenix.org/conference/fast22/presentation/wang)（已發表、在阿里雲實際上線的規則式方法）、知道未來的「oracle」（理論上限）、NVMe FDP 主機提示（可以加上檢查，丟掉不準的提示），以及決策樹預測器。
- Wear leveling（讓每個 block 的抹除次數平均）：動態與靜態兩種。
- DRAM-less 模式：對應表只快取一部分，計算多出來的對應表讀寫。
- GC 對寫入延遲的影響，可以選 burst 或 paced GC。
- 斷電復原：用 checkpoint 加上每個 page 的備用區（OOB）重建對應表，再跟真正的表比對。
- 合成 workload（循序、均勻隨機、80/20、Zipf，以及 SSD 耐用度的標準測試 JESD219）和真實的 block trace（MSR Cambridge、Alibaba、Tencent）。
- 用公開的請求紀錄產生 LLM KV cache 對 SSD 的寫入。
- 影子對照表：每次讀取都檢查讀到的是不是最新的資料，避免程式有 bug 但數字看起來合理。

## 編譯與執行

需要 `g++`（C++17）和 `make`，我在 WSL2 Ubuntu 上開發。

```bash
make            # 產生 build/ftlsim 和 build/test_ftl
make test       # 正確性測試
./build/ftlsim --workload=zipf --gc=greedy --placement=sepbit --op=0.14
./build/ftlsim --help
```

輸出是一個 JSON 物件，包含 WAF、GC 次數、抹除次數的分布等等。

每次執行會先把整顆 SSD 寫滿一次，再寫 `--warmup` 倍容量（不計入結果），最後寫 `--writes` 倍容量（計入結果）。整段寫入會先錄下來再重播，所以每種擺放方式拿到的寫入完全一樣。

### 真實 trace

SNIA IOTTA 上的 trace 要用瀏覽器手動下載（網站會擋程式）。把 MSR Cambridge 的 `.tar` 檔放進 `trace/`，然後：

```bash
bash scripts/prep_msr.sh trace     # 解壓並轉換 12 個 volume
python3 scripts/experiment.py --grid trace --traces trace/unified/*.csv --out results/msr_grid.csv
```

其他格式：`python3 tools/convert_trace.py {msr|alibaba|tencent} <檔案> -o out.csv`，再執行 `./build/ftlsim --trace=out.csv --size-to-trace`。

### 圖表

```bash
bash scripts/figure_data.sh     # 跑出圖表需要的實驗資料
bash scripts/ml_cost.sh && bash scripts/ml_online.sh   # ml.png 的資料（需要 MSR trace）
uv run scripts/plots.py         # 產生 docs/figures/*.png
```

### 機器學習預測器

```bash
bash scripts/ml_pipeline.sh zipf 0.14     # 合成資料：用一次執行訓練，用另一次測試
bash scripts/ml_traces.sh trace/unified "hm_0 proj_0" "mds_0 ts_0" 0.07   # 用部分 volume 訓練，在其他 volume 測試
```

訓練用 Python 的 scikit-learn，透過 [uv](https://docs.astral.sh/uv/) 執行。決策樹存成簡單的節點表（123 個節點約 1.2 KB），由 C++ 端讀進來。它用到的特徵，每個邏輯 page 需要 2 bytes 記憶體。

## 模擬器算得對嗎？

- 循序覆寫整顆 SSD，每種 GC 策略的 WAF 都剛好是 1.00000。
- FIFO 清理搭配均勻隨機寫入有已知的公式（Desnoyers，SYSTOR'12）。OP 從 5% 到 40%，模擬結果和公式都只差 0.1–0.5%。
- 測試裡每種 GC 策略、每種擺放方式、兩種 wear leveling 都通過影子對照表檢查。

![模擬器 vs. 公式](docs/figures/validation.png)

## 結果

### 真實伺服器（MSR Cambridge，12 個 volume）

12 個 volume 的平均 WAF，越低越好。

| GC、預留空間 | 不分冷熱 | 依寫入次數 | SepBIT | oracle |
|---|---|---|---|---|
| greedy，7% | 2.63 | 2.50 | 1.88 | 1.03 |
| greedy，14% | 1.54 | 1.47 | 1.27 | 1.00 |
| cost-benefit，7% | 1.64 | 1.55 | 1.21 | 1.02 |

![各 volume 的 WAF](docs/figures/msr_placement.png)

oracle 在每個 volume 都接近 1.0，表示在真實資料上，只要知道資料會活多久，就能省下很多寫入。SepBIT 拿到了其中不少；只算每個位址被寫了幾次的效果就差很多。

### 預留空間要多少才夠？

![WAF 和預留空間的關係](docs/figures/op_msr.png)

預留空間每多 1%，省下的寫入就比前一個 1% 少。greedy GC、不分冷熱時，OP 從 5% 加到 7%，每 1% 讓 WAF 降 0.38；超過 20% 之後，每 1% 只降不到 0.02。大約在 10–14% 開始變平，真實 trace 和合成 workload 都一樣（`python3 scripts/op_knee.py results/msr_op.csv`）。

冷熱分離可以換到預留空間：greedy + SepBIT 在 OP 14% 時是 1.27，和不分冷熱、OP 20% 的 1.27 一樣。等於多還給使用者大約 6% 的容量。

接著是機器學習的部分（greedy，7%）：

- 用 5 個 volume 訓練、在另外 7 個沒看過的 volume 測試，決策樹有 6 個輸給 SepBIT，只有 src1_2 小贏（1.74 對 1.77）。
- 改用 volume 自己的資料訓練，4 個裡贏了 2 個（mds_0 1.58 對 1.60，wdev_0 1.75 對 1.85）。
- 讓 SepBIT 先判斷，決策樹只負責細分剩下的資料，結果和 SepBIT 相差都在 4% 左右以內，有好有壞。

為了確認輸的原因，我又跑了 `bash scripts/ml_compare.sh`（一樣 5 個訓練、7 個測試，GC 都用 SepBIT 的規則）：

- 資料量不是問題：Gradient Boosting 只用 1% 的訓練資料，預測壽命的 R² 就有 0.848，用全部 564 萬筆也只到 0.854。
- 模型變大有一點用但不夠：從 1.3 KB 的決策樹換成 79 KB 的 Gradient Boosting（100 棵樹），7 個 volume 的平均 WAF 從 2.02 降到 1.90，還是輸 SepBIT 的 1.81。
- 加三個新特徵（一天中的哪個小時、位址在碟上的位置、離上次寫入過了幾秒）沒有幫助：R² 幾乎不變，WAF 還略差。

所以光是換模型、加特徵都贏不了。離 oracle 的差距是真的存在，但很大一塊缺的資訊在主機那邊（哪個檔案、哪個應用程式）。

後來我發現問題出在用法，不在模型（`bash scripts/ml_cost.sh`）。原本模型用固定的分界判斷冷熱（例如「活不到容量的 1/8 算熱」）。改成拿預測的壽命跟 SepBIT 的動態門檻 ℓ 比（ℓ 是最近被回收的熱 block 平均活了多久），再把不熱的資料依 4ℓ、16ℓ 細分成 3 組：

| 方法 | 7 個 volume 平均 WAF | 贏 SepBIT 幾個 |
|---|---|---|
| SepBIT | 1.81 | |
| 決策樹，固定分界 | 2.02 | 1 |
| SepBIT 規則切 4 組（對照組，沒有模型） | 1.75 | 7 |
| 決策樹 + ℓ，4 組 | 1.72 | 7 |

同一棵 1.3 KB 的決策樹，WAF 從 2.02 降到 1.72。不過要誠實地扣掉組數變多的功勞：不用模型、只把 SepBIT 切成同樣 4 組就有 1.75。所以進步裡大約 3/5 來自多分組，2/5 來自模型。另外也試了讓模型「不輕易判成熱」的不對稱訓練（quantile loss），只在固定分界時有幫助（2.02 → 1.89），用 ℓ 之後就沒差了。

兩個補充檢查：
- 只用 volume 自己前半段的資料訓練、在後半段測（`bash scripts/ml_online.sh`）：平均 1.58，SepBIT 1.68，4 組對照組 1.63，7 個裡贏對照組 5 個。
- OP 14% 時，模型和 4 組對照組打平（都是 1.21，SepBIT 1.23）。備用空間多時，模型的優勢就不見了。

再檢查三件事（都是 OP 7%、同樣 5 個訓練、7 個測試）：

- **換 seed 還在嗎**（`bash scripts/ml_seeds.sh`）：用 5 組不同的 seed 重新抽訓練資料、重新訓練，模型平均 1.714，標準差 0.007；比對照組好 0.037 ± 0.007，最差的 seed 也好 0.033。7 個 volume 贏 6 個（配對 t 檢定 p = 0.04）。所以模型的貢獻不是運氣，但量不大，而且 web_0 佔了最多（不算它，其他 6 個平均好 0.025）。
- **分更多組會更好嗎**（`bash scripts/ml_splits.sh`）：2 → 3 → 4 組明顯變好，再多就沒有了。規則版 4 組 1.75、6 組 1.75、8 組 1.75；分界點選 2ℓ/8ℓ、4ℓ/16ℓ 或 8ℓ/64ℓ 差不多。OP 14% 時 8 組反而比 4 組差，多開的寫入點會吃備用空間。
- **讓模型直接學它要回答的問題**（`bash scripts/ml_ell_target.sh`）：模型原本學「活多久（以容量為單位）」，但用的時候是跟 ℓ 比。改成把當下的 ℓ 當特徵、直接學「活多久 ÷ ℓ」，3 組 seed 平均 1.694，是目前最好的；但跟原本相比只有 7 個裡 4 個比較好（p = 0.38），還不能說一定比較好。改成直接分類「放第幾組」反而沒用（1.749，跟對照組一樣），雖然分類準確率比 SepBIT 的規則還高（0.72 對 0.68）。

還有兩個方向，結果都是「不需要」：

- **讓模型也決定 GC 搬出來的資料放哪**（`bash scripts/ml_gc_model.sh`）：寫入時記下模型預測的壽命，GC 時用「預測壽命 − 已經活的時間」當剩餘壽命分組（預測已經過期就退回 SepBIT 的「已經活多久」）。5 組 seed 平均 1.710，原本用 SepBIT 規則是 1.714，差 0.004 ± 0.008（7 個好 4 個，p = 0.55），等於沒差。資料撐到被 GC 搬，「已經活了多久」本身就是夠好的線索。
- **定期用新資料重新訓練有用嗎**（`bash scripts/ml_retrain.sh`）：把每個 volume 的一週切成 4 段，固定在最後一段測試。只用第 1 段訓練（舊）1.299、只用第 3 段（最新）1.309、用前 3 段（全部）1.296，差不多；都比 4 組對照組的 1.349 好（7 個贏 6 個）。在這一週內，伺服器的行為夠穩定，訓練一次就夠了。

另外修了一個不公平的地方：模型版原本多報了一個寫入點，GC 因此多留了一個空 block，等於讓模型吃了一點虧。修正後模型從 1.72 變 1.714；只分 2 組時是 1.79，比 SepBIT 的 1.81 好一點點（7 個贏 3 個），差別不大。

![模型的進步從哪裡來](docs/figures/ml.png)

### 沒有 DRAM 的控制器：對應表放不下怎麼辦

很多消費級 SSD 控制器沒有 DRAM，L2P 對應表（每個 page 4 bytes，1 TB 的碟大約 1 GB）只有一小部分放得進晶片上的 SRAM，或借用主機記憶體的 HMB。其他部分以 map page 的形式存在 flash 上。查表沒命中就要先從 flash 讀 map page；被改過的 map page 被擠出去時要寫回 flash，這本身就是另一種寫入放大。`--map-cache=F` 讓控制器快取 F 比例的 map page（LRU），`bash scripts/map_cache.sh` 在 12 個 MSR volume 上掃過不同大小（greedy、OP 7%）。「多出」是每次 host 寫入平均要多寫回幾個 map page。

| 快取對應表的比例 | 不分冷熱 | SepBIT |
|---|---|---|
| 1/1024（每 TB 幾 MB 的 SRAM） | 2.63 → 3.23（+0.60） | 1.88 → 2.33（+0.45） |
| 1/256 | +0.46 | +0.33 |
| 1/64 | +0.31 | +0.20 |
| 1/16（每 TB 64 MB 的 HMB） | 2.63 → 2.83（+0.20） | 1.88 → 1.98（+0.10） |
| 1/4 | +0.08 | +0.03 |

- 快取只有 SRAM 那麼小時，對應表的寫入讓 SepBIT 的 WAF 多了大約四分之一；有 HMB 那麼大時，只多 5% 左右。
- 冷熱分離也讓對應表的寫入少一半：GC 每搬一個 page，它的對應也要更新，而這些 page 散在各處。GC 搬得少，要更新的 map page 就少。
- 只看命中率會誤判。快取 1/1024 時，SepBIT 的命中率反而比不分冷熱低一點（0.77 對 0.78），但每次 host 寫入要讀的 map page 比較少（0.45 對 0.60），因為 GC 搬得少，查表的次數本來就少。

簡化的地方：map page 只算成多寫的量，沒有真的佔空間、也不會被 GC；沒有把多次更新合併再寫回（真正的韌體會這樣做），所以這些數字偏高；trace 只有寫入，所以快取裡的 map page 幾乎都被改過。

### 斷電：重建對應表

L2P 對應表放在 RAM 裡，突然斷電就沒了，開機時要重建。每個 flash page 有一小塊備用區（OOB），FTL 寫資料時順便記下這個 page 是哪個 LPN、第幾版，重建時每個 LPN 取最新的版本。把每個 page 的 OOB 都讀一遍可行但很慢，所以韌體會不定期把整張表存到 flash（checkpoint），斷電後只要掃 checkpoint 之後寫過的 block。`--checkpoint=F` 每寫 F 倍容量存一次表；每次存之前，模擬器先假裝斷電，用上一次的 checkpoint 加上 OOB 掃描重建，再跟真正的表逐筆比對。`bash scripts/rebuild.sh` 在 12 個 MSR volume 上跑（greedy、OP 7%）。「掃描」是重建時要讀的 page 佔全部實體 page 的比例。

| 多久存一次 | 每次 host 寫入多寫的 map page | 掃描，不分冷熱 | 掃描，SepBIT |
|---|---|---|---|
| 每 1/16 容量 | 0.016 | 5.8% | 4.2% |
| 每 1/4 容量 | 0.004 | 11.5% | 9.0% |
| 每 1 倍容量 | 0.001 | 19.1% | 16.3% |
| 每 4 倍容量 | 0.0003 | 27.2% | 25.0% |
| 不存 | 0 | 99.9% | 99.6% |

- 重建出來的表全部跟真正的表一樣（96 次執行、大約 6,000 次模擬斷電，錯誤 0 筆）。
- 取捨很直接：存的頻率高 4 倍，map page 的寫入就多 4 倍，但掃描量減少不到 4 倍。一個 4 KiB 的 map page 裝得下 1024 筆，所以 checkpoint 的代價大約是每次 host 寫入 1 / (1024 × F)。
- 就算很少存，掃描量也遠低於全部掃一遍，因為放冷資料的 block 一直沒被改寫，可以直接跳過。這又是一個冷熱分開放的好處。
- 存得頻繁時，SepBIT 要掃的少大約四分之一，因為兩次 checkpoint 之間 GC 寫得比較少。
- 這個模型沒有記錄 TRIM，所以被 TRIM 掉、但舊資料還在 flash 上的 LPN，重建後會「復活」。單元測試裡有驗證這個現象；MSR trace 沒有 TRIM，所以這裡看不到。真正的韌體會另外記錄 TRIM 來避免。

簡化的地方：斷電一律發生在下次 checkpoint 之前（最糟的時間點）；checkpoint 的寫入有算，但沒有加進 WAF；掃描只算讀幾個 page，沒有時間。

### 寫入延遲：GC 在寫入路徑上跑的時候

WAF 只說了 SSD 多寫了多少，沒說 host 的一筆寫入要等多久。`--latency=F` 加了一個簡單的排隊模型：寫入以固定速率進來（不做 GC 時最高速率的 F 倍；8 個 die，每次 program 600 µs），每筆寫入要等它裡面 GC 做的事做完（每搬一個 page 讀 50 µs + 寫 600 µs，每次抹除 3 ms，平均分給 8 個 die）。沒有寫入快取，也沒有背景 GC，所以這是韌體想辦法要藏起來的最壞情況。

兩種 GC 的跑法：
- **burst**（模擬器原本的做法）：空的 block 不夠時，碰到門檻的那筆寫入一次回收整個 victim，直到夠了為止。
- **paced**（`--gc-soft=N`）：空 block 少於門檻 + N 時，每筆 host 寫入都順便搬目前 victim 的幾個 page，速度大約是跟得上所需的兩倍（valid ÷（每個 block 的 page 數 − valid））。

`bash scripts/latency.sh` 在 12 個 MSR volume 上比較兩種（greedy、OP 7%、負載 0.2）。延遲單位是 ms，取 12 個 volume 的中位數。

| 擺放方式 | GC | WAF | 平均 | p99 | p99.9 | 最大 |
|---|---|---|---|---|---|---|
| 不分冷熱 | burst | 2.63 | 9.1 | 53.5 | 59.8 | 72.0 |
| host / GC 分開（`sepgc`） | burst | 2.55 | 7.2 | 41.5 | 57.5 | 63.4 |
| host / GC 分開（`sepgc`） | paced | 2.60 | 2.7 | 20.2 | 28.6 | 40.3 |
| SepBIT | burst | 1.88 | 4.2 | 52.9 | 88.4 | 140.3 |
| SepBIT | paced | 1.91 | 1.5 | 22.7 | 42.2 | 82.1 |

- WAF 低不代表尾端延遲好。burst GC 下，SepBIT 的平均延遲少一半，但 p99.9 和最壞情況反而變差（88 對 60 ms、140 對 72 ms）。用完空 block 的那筆寫入，有時要連續回收很多個 victim：中位數的 volume 上，最慘的一筆寫入要等 1,518 個 page 搬完，不分冷熱是 865 個。SepBIT 有 6 個寫入點，GC 搬的資料本身也一直在用掉空 block。
- paced GC 用多 1–2% 的 WAF 換掉大部分的問題：SepBIT 的 p99 從 53 降到 23 ms，最壞從 140 降到 82 ms。
- paced GC 的前提是 GC 搬的資料要有自己的 block。完全不分（所有東西寫進同一個 block）時，pacing 會讓 GC 搬的冷資料和 host 的熱資料交錯寫進同一個 block，WAF 從 2.63 變 4.31，12 個 volume 有 4 個跟不上負載。只要讓 GC 有自己的 block（`sepgc`）就回到 2.60。

簡化的地方：所有 die 合成一個 FIFO 佇列；寫入速率固定，沒有用 trace 的時間；沒有讀取；沒有寫入快取；program 和 erase 不能暫停（suspend/resume）。

### LLM 推論會不會把 SSD 寫壞？

聊天機器人回答時，會替讀過的每個 token 留下中間結果，叫做 KV cache。存起來，下一輪對話就不用重算；但它非常大，所以伺服器會把它放到 SSD。[Gandalf 論文](https://arxiv.org/abs/2610.30791)（2026 年 10 月）估計，這樣幾天到幾個月就會把一顆 SSD 的壽命用完。它的模擬器把 WAF 當成 1，並說壽命因此可能估得太長。（作者有用 SSD 模擬器做過小規模驗證，但沒有列出 WAF。）我用模擬的 FTL 實際量出 WAF，結果相反，是估得太短。

原因在「保固寫入量」的意思。標示每天可寫 1 次整碟（1 DWPD）的 SSD，是用小筆隨機寫入測的，裡面已經含了很多寫入放大。Micron 7450 的規格書把同一顆碟的兩種情況都列出來：

| SSD | 4K 隨機寫入（保固值） | 128K 循序寫入 | 比值 |
|---|---|---|---|
| PRO 960 GB，1 DWPD | 1,700 TB | 6,400 TB | 3.76 |
| MAX 800 GB，3 DWPD | 4,300 TB | 7,800 TB | 1.81 |

所以問題變成：KV cache 的寫入落在這兩欄之間的哪裡？`tools/kv_trace.py` 把請求紀錄重播到 100 GB DRAM + 1 TB SSD 的快取（LRU 淘汰），再由 ftlsim 量出寫到 SSD 的 WAF。模擬的備用空間調到讓 4K 隨機寫入的 WAF 跟規格書的比值一樣（1 DWPD 是 17%，3 DWPD 是 46%）。用了兩份公開 trace：Qwen 聊天（2 小時）和 Claude Code 的工作階段。「混合」模型是一般 attention 混搭 linear attention，每個請求會多一塊很大的 state（150 或 450 MB）。

1 DWPD 的碟，greedy GC：

| Trace | 模型 | 每天寫幾次整碟 | WAF | 天數，WAF 當成 1 | 天數，模擬結果 |
|---|---|---|---|---|---|
| Qwen 聊天 | 一般模型（dense） | 41 | 1.37 | 43 | 118 |
| Qwen 聊天 | Qwen3.5-27B（混合） | 125 | 1.46 | 14 | 37 |
| Qwen 聊天 | Kimi-K3（混合） | 253 | 1.35 | 7 | 20 |
| Claude Code | 一般模型（dense） | 37 | 1.31 | 47 | 137 |
| Claude Code | Qwen3.5-27B（混合） | 56 | 1.28 | 32 | 94 |
| Claude Code | Kimi-K3（混合） | 60 | 1.05 | 29 | 105 |

- **直接拿保固值來算太悲觀**：1 DWPD 的碟差 2.4–3.7 倍，3 DWPD 的碟差 1.7–1.8 倍。144 次 LRU 實驗全部如此，包括不同模型、碟的大小（1–4 TB）、superblock 大小（1–6 GB）、GC 策略和有沒有 TRIM。就算備用空間只有 7%，WAF 到 1.4–2.4，還是差 1.6–2.7 倍。
- **論文的主要結論還是成立。** 寫入量實在太大，沒有任何一種設定接近 5 年。最長的是 3.4 年（4 TB、3 DWPD），1 TB 的碟大多只能撐幾週到幾個月。
- **寫得少不代表 WAF 低。** 把 linear state 留在 DRAM、只把 KV 寫到 SSD（論文的基本想法，不是它完整的策略），Kimi-K3 在 Claude Code 上的寫入量少了 4.6 倍，但 WAF 從 1.05 升到 1.54，所以壽命是 3.1 倍，不是 4.6 倍。因為大塊的 state 本來就是整大片覆寫，對 GC 很友善。未命中率從 4% 升到 8%；在 Qwen 聊天上更從 58% 升到 95%，因為 100 GB 放不下夠多的 state。
- **留 10% 空間不用有效，但一定要搭配 TRIM。** WAF 降到 1.01–1.13，壽命多 3–29%，未命中率最多只增加 1.3 個百分點。沒有 TRIM 的話，SSD 不知道那些空間是空的，WAF 幾乎不變。
- **環狀寫入不是白賺的。** WAF 會剛好是 1，但會把還在用的資料也丟掉。在 Qwen 聊天上，壽命多 34–43%，未命中率多 2–7 個百分點；在 Claude Code 上，要多寫 11–30%，剛好把好處抵消，未命中率還大約加倍。

**換成別的碟會怎樣？** 答案取決於一個數字：規格書上的循序耐用度除以隨機耐用度。我把這個比值從小掃到大，每次都調整備用空間，讓 4K 隨機寫入的 WAF 剛好等於它（每列 6 種情況：2 份 trace × 3 個模型）。

| 規格書的循序 ÷ 隨機 | KV cache 寫入的 WAF | 用保固值算，壽命被低估 |
|---|---|---|
| 1.5 | 1.00–1.02 | 1.5 倍 |
| 2 | 1.01–1.06 | 1.9–2.0 倍 |
| 3 | 1.03–1.25 | 2.4–2.9 倍 |
| 4 | 1.07–1.49 | 2.7–3.7 倍 |
| 5 | 1.15–1.61 | 3.1–4.4 倍 |
| 7 | 1.32–1.82 | 3.9–5.3 倍 |

![低估倍數和規格書比值的關係](docs/figures/kv_ratio.png)

規格書上兩個數字差越多，用保固值算就低估越多。要套用的話，得找同時列出這兩個數字的碟，大部分規格書只寫隨機的。除了 Micron，[Western Digital 的技術文件](https://documents.sandisk.com/content/dam/asset-library/en_us/assets/public/western-digital/collateral/tech-brief/tech-brief-matching-ssd-endurance-to-common-enterprise-applications.pdf)也寫到 Ultrastar DC SA210（SATA）循序是 0.7 DWPD，比較隨機的工作負載是 0.1，比值大約 7。數字只有一位，只能當粗略的旁證，但方向一致。

**相關研究。** [LifeKV](https://doi.org/10.1109/IISWC71020.2026.00028)（IISWC 2026）也在看 KV cache 寫入的 WAF，但目的是降低它：把資料依用途分成四類，用 FDP 分開放。我只讀得到摘要，裡面沒有提到 SSD 壽命。摘要說 WAF 平均降了 44.9%（36 種設定的幾何平均）。WAF 不會低於 1，所以它原本的 WAF 平均至少有 1.8，比我主表的 1.05–1.46 高，原因從摘要看不出來。如果 WAF 是 1.8，1 DWPD 的碟用保固值算，壽命會被低估約 2.1 倍，而不是 2.4–3.7 倍。

這些數字可以信到什麼程度：

- 我的轉換工具在 Qwen trace 上算出每天寫 125 和 253 次整碟，論文是 130 和 274。Claude Code 的 LRU 未命中率，我是 4.2%，論文是 4.7%。其他數字差得比較多：論文的 LRU 在 Qwen 聊天上寫入量是我的兩倍，因為我的快取不會重寫 SSD 上還有的資料。
- Claude Code 的天數不要當真。同樣把 WAF 當成 1，Kimi-K3 用 LRU 時論文算出約 4 個月，我是 29 天。我假設所有工作階段都在一天內開始；如果實際步調比較慢，我的兩欄天數會一起變長。兩欄之間的倍數比較可靠。
- 天數只根據一家廠商的規格書，而且規格書說那些是理論最大值。模型也假設循序寫入的 WAF 是 1。如果廠商把隨機的保固值訂得比較保守，比值就會偏高，低估的倍數也會跟著偏高。
- 壽命用平均磨損來算。跑比較久時，磨損最多的 block 是平均的 1.2–1.4 倍；開靜態 wear leveling 會讓 WAF 多 1–2%，但差距幾乎沒縮小，因為這種資料很少是真的不動的。
- 把 trace 重播四次，WAF 會高 3–8%。Claude Code 的 trace 沒有每個工作階段的開始時間，我是隨機排的；換別的隨機時間，WAF 最多差 9%。
- 沒有模擬檔案系統，而且整顆碟只給快取用。真實伺服器如果混進其他小筆寫入，WAF 會更高。

```bash
python3 scripts/kv_endurance.py qwen qwen_traceA_blksz_16.jsonl   # 來自 alibaba-edu/qwen-bailian-usagetraces-anon
python3 scripts/kv_endurance.py cc traces.jsonl                   # 來自 semianalysisai/cc-traces-weka-062126（1.8 GB）
uv run scripts/plots.py                                           # 產生 kv_ratio.png
```

### FDP：主機的提示如果是錯的呢？

有了 NVMe FDP，主機可以告訴 SSD 哪些資料會一起失效。提示準的話幫助很大，不準反而有害。`--placement=fdp-trust` 讓 SSD 自己檢查：它記住每個 page 上一次的提示（1 byte），等這個 page 被改寫，或 GC 發現它活得太久，就知道提示準不準。準確率不到 90%（`--trust-min`）的提示分組會被忽略，改由 SepBIT 決定。

Zipf 寫入、OP 14% 的 WAF，3 個 seed 平均（`bash scripts/fdp_trust.sh`）。「FDP」是一律照提示放，GC 時再重新分組。SepBIT 不用提示：cost-benefit GC 是 2.77，greedy 是 3.55。

| 提示 | cost-benefit：FDP | cost-benefit：信任 0.9 | greedy：FDP | greedy：信任 0.9 | greedy：信任 0.99 |
|---|---|---|---|---|---|
| 全部正確 | 1.51 | 1.57 | 2.31 | 2.46 | 2.46 |
| 10% 換成隨機 | 2.50 | 2.62 | 4.18 | 4.01 | 3.86 |
| 30% 換成隨機 | 3.30 | 2.73 | 4.12 | 4.00 | 3.67 |
| 50% 換成隨機 | 3.53 | 2.82 | 4.13 | 3.90 | 3.67 |
| 正確，但只分「短命」和「長命」 | 2.40 | 2.43 | 3.82 | 3.97 | 3.97 |

- **搭配 cost-benefit GC，這個檢查值得做。** 提示準的時候，好處幾乎都保留（比 SepBIT 低 43%）；一半提示被換掉時，只比 SepBIT 高 2%，不檢查的話會高 27%。
- **搭配 greedy GC 就不值得。** 除非提示全對，不然直接用 SepBIT 比較好。只信一部分分組是最糟的組合；把標準拉高到 0.99 會好一點，但還是比 SepBIT 高 3–9%。
- **正確不等於有用。** 只分長短的提示從來不會錯，所以檢查永遠相信它，但在 greedy GC 下反而比 SepBIT 差。這個檢查量的是準不準，不是照著做能不能降低 WAF。
- 它沒辦法完全退回到 SepBIT 的水準。差距大約一半來自多開的 block（11 組，SepBIT 是 6 組），它們會吃掉備用空間。
- OP 7% 時結論一樣，但 cost-benefit GC 最差的情況會比 SepBIT 高 6%（5.09 對 4.82）。

這些實驗都先寫 15 倍容量才開始量。因為第一次寫滿整顆碟時也會照著提示放，影響要很久才會消失：只先寫 3 倍的話，greedy 加上全對的提示看起來是 1.81，不是 2.46。這裡只測了 Zipf 寫入，沒有測真實 trace。

### 合成 workload

- Zipf 寫入、OP 14%：SepBIT 把 WAF 從 4.62 降到 3.55。均勻隨機寫入下怎麼分都沒用，多開的寫入點只會吃掉備用空間。
- 寫入偏斜時 `cost-benefit` 比 `greedy` 好，均勻寫入時反而比較差。
- FDP 主機提示：提示完全正確時是 1.93。如果一半的提示是錯的，而且 GC 只能在原本的分組內搬資料，WAF 是 5.03，比完全不分（4.62）還差；如果允許 SSD 在 GC 時自己重新分組，可以降到 4.14。
- 80% 資料永遠不改寫時的 wear leveling：

  ![抹除次數分布](docs/figures/erase.png)

  動態 wear leveling 在這裡完全沒用：它只會在空的 block 之間挑，而存放冷資料的 block 永遠不會變空。靜態 wear leveling 會主動把冷資料搬走，抹除次數的標準差從 44.7 降到 5.1，代價是 WAF 多 7%。它只搬「其他 block 平均被抹了三次，自己卻一直沒動」的 block；如果只看抹除次數，會連還在用的資料也搬，在 KV cache 寫入下，有 block 磨損到平均的 4.7 倍。冷資料搬去哪很重要：在測試裡，把它放回熱資料的 block 會讓 WAF 從 1.16 升到 3.68；改放到抹除次數最高的空 block，只升到 1.33。

## 限制

- 小於 4 KiB 的寫入當作整頁寫入。
- 真實 trace 只保留寫入，而且位址會壓縮到實際寫過的範圍（以 1 MiB 為單位）。
- 延遲模型只是一個固定時間的排隊模型，不是完整的 SSD 時序模型（見上面）。

## 目錄結構

```
src/        模擬器（nand、ftl、gc_policy、placement、predictor、map_cache、latency、workload、sim、main）
tests/      正確性測試
tools/      trace 轉換工具、KV cache 模型
scripts/    實驗矩陣、KV cache 壽命、ML 訓練與流程
```
