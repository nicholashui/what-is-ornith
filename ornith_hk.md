# Ornith-1.0：實用指南

**來自 DeepReinforce 的自我改進式智能編程大語言模型**

*更新於 2026 年 6 月 27 日 — 整合官方來源 + 早期 YouTube 報導和本地測試見解*

---

## 目錄

1. [什麼是 Ornith-1.0？](#1-什麼是-ornith-10)
2. [Ornith 模型家族](#2-ornith-模型家族)
3. [性能與基準測試](#3-性能與基準測試)
4. [核心技術：自我搭架](#4-核心技術自我搭架)
5. [入門：本地推理](#5-入門本地推理)
6. [生產服務](#6-生產服務)
7. [真實世界演示與智能代理工作流](#7-真實世界演示與智能代理工作流)
8. [代理構建者最佳實踐](#8-代理構建者最佳實踐)
9. [限制與早期社群反饋](#9-限制與早期社群反饋)
10. [資源與引用](#10-資源與引用)

---

## 1. 什麼是 Ornith-1.0？

Ornith-1.0 是由 DeepReinforce 於 2026 年 6 月底發布的開源（MIT 授權）**智能編程大語言模型**家族。

與僅生成解決方案的傳統模型不同，Ornith 模型**在訓練過程中學會生成自己的任務特定搭架和框架**。這種「自我搭架」能力使它們能夠為複雜的智能代理工作流自主設計編排邏輯。

### 主要亮點
- **四種模型大小**：9B 密集、31B 密集、35B MoE 和 397B MoE 旗艦。
- **通過 RL 自我改進**：模型聯合優化搭架（框架）和解決方案展開。
- **強大的智能代理性能**：在 Terminal-Bench 和 SWE-Bench 上與 Claude Opus 4.7 等封閉模型競爭或超越。
- **適合本地使用**：特別是帶有 GGUF 量化的 9B 變體。
- **OpenAI 兼容**，原生支援工具調用和推理跡線（`<think>` 區塊）。

早期 YouTube 報導（Sam Witteveen 介紹 + 多個本地測試影片）突顯了其在完全私有、離線智能編程系統方面的潛力。

---

## 2. Ornith 模型家族

| 模型 | 架構 | 基礎模型 | 最適合 | 近似大小（bf16） |
|------|------|---------|--------|----------------|
| Ornith-1.0-9B | 密集 | Qwen 3.5 | 本地/邊緣部署，快速迭代 | ~19 GB |
| Ornith-1.0-31B | 密集 | Gemma 4 | 平衡本地/伺服器使用 | — |
| Ornith-1.0-35B | MoE | Qwen 3.5 | 強性能與效率 | — |
| Ornith-1.0-397B | MoE（旗艦） | Qwen 3.5 | 最大性能 | — |

**共同特性**：
- 在強大基礎模型上後訓練。
- 專為智能編程設計：規劃、工具使用、真實環境中的代碼生成。
- 支援長上下文（服務配方中最高 262K）。
- 輸出結構化推理（`<think> ... </think>`）和工具調用。

---

## 3. 性能與基準測試

### Ornith-1.0-9B 亮點

| 基準 | Ornith-1.0-9B | Qwen3.5-9B | Gemma4-31B |
|------|--------------|------------|------------|
| Terminal-Bench 2.1 (Terminus-2) | **43.1** | 21.3 | 42.1 |
| SWE-Bench Verified | **69.4** | 53.2 | 52.0 |
| SWE-Bench Pro | **42.9** | 31.3 | 35.7 |
| ClawEval Avg | **63.1** | 53.2 | 48.5 |

**旗艦（397B MoE）**：
- Terminal-Bench 2.1：**77.5**（擊敗 Claude Opus 4.7 的 70.3）
- SWE-Bench Verified：**82.4**

---

## 4. 核心技術：自我搭架

### 工作原理
在 RL 訓練期間，Ornith 使用**兩階段過程**：
1. **搭架提案**：給定任務和前一搭架，模型提出改進的框架/編排邏輯。
2. **解決方案展開**：根據新搭架生成解決方案。

成功展開的獎勵**同時更新**搭架生成器和解決方案生成器。

### 獎勵入侵防護
- 不可變執行環境
- 確定性監控器將無效動作歸零
- 凍結的 LLM 裁判作為否決層

---

## 5. 入門：本地推理

### 推薦起點：9B GGUF
**9B 模型**（特別是量化 GGUF 版本 ~5.6-9.5 GB）最適合消費級硬體本地使用。

### 快速本地測試（Transformers）
```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "deepreinforce-ai/Ornith-1.0-9B"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, dtype="auto", device_map="auto"
)

messages = [{"role": "user", "content": "寫一個 Python 函數 is_prime(n)。保持簡潔。"}]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
generated = model.generate(
    **inputs, max_new_tokens=512, do_sample=True,
    temperature=0.6, top_p=0.95, top_k=20
)
output_ids = generated[0][inputs.input_ids.shape[1]:]
print(tokenizer.decode(output_ids, skip_special_tokens=True))
```

**推薦採樣**：`temperature=0.6`、`top_p=0.95`、`top_k=20`。

---

## 6. 生產服務

推薦使用 vLLM 或 SGLang，兩者都暴露 OpenAI 兼容 API。

---

## 7. 真實世界演示與智能代理工作流

### 顯著演示
- **SVG 鵜鶘繪圖**：生成乾淨的 SVG 代碼。
- **自適應天氣框架**：在沒有 API 金鑰時自動切換到免費 Open-Meteo API。
- **使用 Hermes Agent 修復錯誤**：22 次工具調用約 3 分鐘完成。
- **互動式模擬**：生成完整的動畫 HTML/JS 模擬。
- **自修復循環**：Ornith 寫代碼、運行、檢測錯誤並自主迭代修復。

---

## 8. 代理構建者最佳實踐

- 使用 `temperature=0.6` 進行大多數智能代理任務。
- 始終解析和記錄 `<think>` 推理跡線。
- 利用長上下文（262K）處理大型代碼庫。
- 讓 Ornith 提出候選框架，然後評估/改進。
- 混合配置：Ornith 做動態搭架生成 + 更強模型做最終驗證。
- GGUF Q4_K_M 或 Q5 提供出色的速度/品質權衡。

---

## 9. 限制與早期社群反饋

### 當前限制
- 主要為**智能編程**優化，非通用對話或創意模型。
- 長思維鏈使推理比典型模型慢。
- 全精度 9B 需要大量 VRAM；量化版本更實用。
- 非常新（2026 年 6 月 25-26 日發布），生產模式仍在形成中。
- 無原生視覺/多模態能力。

### 早期社群印象
- 自適應框架創建和智能代理推理受到**高度讚揚**。
- 9B GGUF 是大多數本地用戶的最佳選擇。
- 出色的隱私/離線能力。
- 與現有代理框架（特別是 Hermes）有很強的協同效應。

---

## 10. 資源與引用

### 官方連結
- **GitHub**: https://github.com/deepreinforce-ai/Ornith-1
- **Hugging Face 集合**: https://huggingface.co/collections/deepreinforce-ai/ornith-10
- **技術博客**: https://deep-reinforce.com/ornith_1_0.html

---

**Ornith-1.0 代表了朝向能夠幫助設計自己認知工具的模型邁出的有意義一步。**它對構建私有、本地優先或自我改進代理系統的開發者特別令人興奮。

*本指南綜合了截至 2026 年 6 月 27 日的官方文檔、GitHub 倉庫、技術博客和早期 YouTube 報導。*

---
