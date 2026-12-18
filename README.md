# Delta Aegis — Regime-Aware Pre-Trade Risk Firewall for Delta AlgoHub

**Team:** `dystopian` | **Team ID:** `TM-72638824713`  
**Competition:** The Algo Trading Innovation Challenge — Delta Exchange × Techfest, IIT Bombay (Round 2 Prototype)  
**Live Web App:** `https://<your-render-url>.onrender.com` *(update immediately after Render deploy)*  
**Selected AlgoHub Features:** **Algo Marketplace** + **Trading Bot (TradingView Webhooks)**

---

## 1. The Product Gap We Solve
Delta Exchange India operates **24×7 INR-settled crypto Futures & Options** (up to 200× perpetual leverage, zero daily close or circuit breakers). Across AlgoHub, two features turn automated signals straight into live orders without human confirmation:
1. **Algo Marketplace:** Subscribers pick strategies from backward-looking metrics and only get a reactive **5%–95% Trailing Stop-Loss slider** across isolated subscriptions.
2. **Trading Bot:** TradingView alerts send a 5-field JSON payload (`symbol, side, qty, trigger_time, strategy_id`) that executes as fixed-lot Market (Taker) orders under a hard **3-second timeout and zero retries**.

**The Gap:** Nothing sits between an automated signal and the matching engine to ask: *Has the market regime broken? Is this strategy decaying right now? Do my isolated bots stack hidden short-volatility risk?*

**Strict Avoid-Zone Compliance:** Delta Aegis builds **zero** natural-language strategy generators, **zero** backtesting suites, and **zero** trading signals. It governs and protects live automated strategies traders already run.

---

## 2. Architecture & Real AI Stack (Running Live on Delta Data)
Delta Aegis connects directly to **Delta Exchange's live public APIs** (`/v2/tickers`, `/v2/l2orderbook`, `/v2/history/candles`, and live options chains on `api.india.delta.exchange` with automatic `api.delta.exchange` fallback — zero private key custody required to stream live markets) and executes five lightweight modules:

1. **Regime Radar (`aegis_engine.py`):** Computes strictly causal features (4h/24h realised vol, vol-of-vol, Kaufman trend efficiency, range×volume shock, live funding, L2 ±0.5% depth, options ATM IV). Fits a **4-state Gaussian HMM** (GaussianMixture + empirical Markov forward smoothing) deterministically mapped to *Calm Range*, *Orderly Trend*, *Leverage-Stretched*, and *Stress Cascade*, paired with **Change-Point probability**, **Mahalanobis Novelty percentile**, and **Split-Conformal uncertainty calibration**.
2. **Strategy DNA:** Runs walk-forward evaluation on live Delta candles for three AlgoHub archetypes (*EMA Trend Bot*, *Grid Mean-Reversion*, *Short-Vol Harvest Seller*), applying **Hierarchical Bayesian Shrinkage** (0–100 Fit Score with credible intervals) and **CUSUM sequential drift detection** (`GREEN / AMBER / RED`).
3. **Portfolio X-Ray:** Aggregates Net **Delta, Gamma, Vega, and Theta** across isolated Marketplace subscriptions + the incoming order, repricing a **3×5 Black-Scholes Spot × IV Stress Grid** against the trader's loss cap.
4. **Pre-Trade Gate (<50 ms) & 8 Guardrails:** Outputs `ALLOW`, `SIZE_DOWN`, `BLOCK`, `ASK_HUMAN`, or `SHADOW_PASS` while enforcing:
   * **G1 Asymmetric Authority:** AI can only reduce risk (`multiplier ∈ [0, 1]`), never add leverage or open trades.
   * **G2 Unconditional Exit Bypass:** `reduce_only=True` orders **always** pass, even under Stress Cascade or an active Kill Switch.
   * **G3 Conformal Abstention:** Uncertain regime sets shrink size rather than hard-blocking.
   * **G4–G6 Caps, Fail-Safe & Shadow Mode:** 4h block expiry, 50% daily block cap, degraded-feed cap, and log-only Shadow Mode.
   * **G7–G8 Isolated Narrator & Audit:** Gemini narrator runs off the critical path with zero trading tools, a regex **Numeric Verifier** blocking hallucinated digits, prompt-injection stripping, a Global Kill Switch, and a **SHA-256 hash-chained ledger** (`aegis_ledger.jsonl`).

---

## 3. Judge Hands-On Verification Guide (4 Interactive Checks)
Open the live web app link and test these four live scenarios (every control responds dynamically to new inputs):
1. **Normal Calm Market (`ALLOW`):** Click **Calm Market** or adjust Qty/Symbol (`BTCUSD` / `ETHUSD`) — watch live Delta prices, Regime Radar, Strategy DNA, and Portfolio X-Ray approve the entry with `<50 ms` Gate latency.
2. **Oct 10 Shock Replay (`SIZE_DOWN` / `ASK_HUMAN`):** Click **Oct 10 Shock** (layers extreme volatility + thinning L2 depth on live Delta data) — watch Regime Radar jump to *Stress Cascade*, X-Ray flag short-Vega stress breach, and the Gate emit a machine-verified Decision Receipt + Delta `/v2/orders` payload.
3. **Unconditional Exit Bypass (`G2`):** Toggle **Global Kill Switch ON** (top right), then click **Reduce-Only** — confirm the Gate unconditionally outputs `ALLOW 100%` so traders are never trapped.
4. **Prompt Injection Shield (`G7`) & Hash Verification (`G8`):** Click **Prompt Inject** to see malicious alert text neutralized, then click **Verify Hash Chain** and explore **Tab 2 (Shadow Scorecard & Value for Delta)** for real 30-day walk-forward drawdown reduction and Delta revenue retention modeling.

---

## 4. Commercial Value for Delta Exchange
Traders who suffer catastrophic 3 AM drawdowns liquidate and churn permanently — generating zero future fee revenue.
* **Acquisition & Activation:** *Regime Fit* badges on Marketplace cards and risk-free **7-Day Shadow Mode** lower the fear of subscribing to a first algo; **Guarded Webhooks** upgrade Trading Bot users with zero PineScript changes.
* **Retention & Fee Revenue:** Surviving the first shock extends active subscriber lifetime and sustains Delta's per-trade taker (`0.05%`) and Marketplace (`0.03%`) notional fee volume — modeled interactively inside Tab 2.
* **Shippable Architecture:** Lightweight Python/FastAPI service with zero heavy infrastructure; deployable natively inline in 90 days (*Shadow Beta → Opt-In Guard → `/aegis/regime` & Delta MCP API*).

---

## 5. Run Locally in 4 Commands
```bash
git clone https://github.com/ajx1tech/delta-aegis.git && cd delta-aegis
python -m venv .venv && .venv\Scripts\activate   # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```
Open `http://127.0.0.1:8000`. *(Optional: add `GEMINI_API_KEY=...` in `.env` for live Gemini 2.5 Flash narration; works 100% out-of-the-box without Delta API keys using Delta's public APIs.)*
