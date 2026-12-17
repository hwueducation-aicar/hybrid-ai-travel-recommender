# 🧳 混合式 AI 旅遊大數據推薦系統（林口 ➔ 台南 ➔ 高雄 ➔ 鵝鑾鼻 5 天 4 夜）

## 1. 專案背景與設計目標
針對「**2 位同學從林口出發，前往台南、高雄、鵝鑾鼻進行五天四夜旅遊，每人總預算 5,000 元（含吃、住、交通與門票）**」的高難度約束問題，純生成式 AI（如 Muse 或一般聊天機器人）容易忽略跨縣市接駁費、四晚住宿加總或觀光區餐飲溢價，導致預算隱性超標（數學幻覺）。

本專案延續原課堂原型之 **Hybrid AI（混合式人工智慧）** 架構並升級為多維度旅遊排程系統：
1. **第一層（確定性大數據引擎 `engine.py`）**：整合交通 (`transport.csv`)、住宿 (`accommodations.csv`)、餐飲 (`food_spots.csv`) 與景點 (`attractions.csv`) 四大結構化資料集，執行雙人分攤折算、學生/平日客運優惠、硬性預算過濾 (`<= 5,000 元/人`) 與多準則加權評分，自動生成逐日 5 天 4 夜明細。
2. **第二層（Zero-Hallucination RAG 語意層 `app.py`）**：將第一層算出的精確行程與金額表格餵給 Gemini (`gemini-2.5-flash`) 生成行前攻略（未輸入 API Key 則使用確定性模板）。
3. **第三層（與 Muse 等 AI 工具實測比較）**：在分頁三提供混合式系統與 **Muse**（及 ChatGPT、Antigravity）的同題量化比較與預算拆解對照。

## 2. 專案檔案結構
```text
20261217_/
├── app.py                  # Streamlit 主介面與三頁籤互動看板
├── engine.py               # 混合式旅遊推薦引擎與 5 天 4 夜行程排程邏輯
├── requirements.txt        # 套件相依清單
├── README.md               # 專案說明文件
├── data/
│   ├── transport.csv       # 跨區與市區交通組合資料
│   ├── accommodations.csv  # 台南、高雄、恆春/墾丁住宿資料
│   ├── food_spots.csv      # 5 天 15 餐在地小吃與分食資料
│   └── attractions.csv     # 景點門票與學生半票規則資料
└── tests/
    └── test_engine.py      # 引擎預算約束與行程加總一致性單元測試
```

## 3. 環境建置與執行方式（Windows PowerShell）

```powershell
# 1. 切換至專案目錄
cd c:\Users\User\Downloads\20261217_

# 2. 使用原工作區虛擬環境（或自行建立 .venv）安裝套件
..\20261217\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. 執行單元測試
..\20261217\.venv\Scripts\python.exe -m unittest discover -s tests -v

# 4. 啟動 Streamlit 推薦系統
..\20261217\.venv\Scripts\python.exe -m streamlit run app.py
```
