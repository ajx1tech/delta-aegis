import time
from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from aegis_engine import (
    DeltaExchangeClient,
    GEMINI_API_KEY,
    HashChainedLedger,
    KillSwitchRequest,
    OverrideRequest,
    PreTradeGate,
    SignalIn,
    compute_portfolio_xray,
    compute_regime_radar,
    compute_shadow_scorecard,
    compute_strategy_dna,
    detect_prompt_injection,
    generate_verified_narrative,
    retrieve_knn_analogues,
)

app = FastAPI(title="Delta Aegis — Pre-Trade Risk Firewall for Delta AlgoHub", version="2.0.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

delta_client = DeltaExchangeClient(ttl_seconds=15)
gate = PreTradeGate()
ledger = HashChainedLedger()


def _strip_internal(regime: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in regime.items() if k != "_internal"}


def _run_pipeline(signal: SignalIn, use_llm: bool = True) -> Dict[str, Any]:
    t_req = time.perf_counter()
    symbol = signal.symbol.upper()
    ticker = delta_client.get_ticker(symbol)
    l2 = delta_client.get_l2_orderbook(symbol, ticker["mark_price"])
    candles = delta_client.get_candles(symbol, resolution="1h", lookback_hours=720)
    options = delta_client.get_options_summary(symbol, ticker["mark_price"])
    account_state = delta_client.get_account_state()

    regime_full = compute_regime_radar(candles, ticker, l2, options, signal.stress_override)
    dna = compute_strategy_dna(signal.strategy_id, candles, regime_full, signal.simulate_drift)
    xray = compute_portfolio_xray(signal, ticker, options, account_state)

    data_age_sec = 0.0 if ticker.get("is_live") else 120.0
    decision = gate.evaluate(signal, regime_full, dna, xray, data_age_sec=data_age_sec)
    knn = retrieve_knn_analogues(regime_full)

    inj_detected, inj_hits = detect_prompt_injection(f"{signal.alert_text or ''} {signal.strategy_id}")
    order_exec = delta_client.execute_or_preview_order(
        ticker, l2, signal.side, decision["final_qty"], signal.reduce_only, execute_live=signal.execute_live_order
    )

    evidence = {
        "signal": {
            "source": signal.source,
            "symbol": symbol,
            "side": signal.side.lower(),
            "original_qty": signal.qty,
            "strategy_id": signal.strategy_id,
            "reduce_only": signal.reduce_only,
            "protection_mode": signal.protection_mode,
            "trigger_time": signal.trigger_time,
        },
        "account_connection": {
            "authenticated": account_state.get("connected", False),
            "env": account_state.get("env"),
            "wallet_equity_usd": account_state.get("wallet_equity_usd"),
            "live_positions_count": len(account_state.get("live_positions", [])),
        },
        "market_snapshot": {
            "mark_price": ticker["mark_price"],
            "funding_bps": ticker["funding_bps"],
            "l2_depth_05pct_usd": l2["depth_05pct_usd"],
            "spread_bps": l2["spread_bps"],
            "atm_iv_pct": options["atm_iv_pct"],
            "is_live": ticker["is_live"],
            "source_url": ticker["source_url"],
        },
        "regime": _strip_internal(regime_full),
        "strategy_dna": dna,
        "portfolio_xray": xray,
        "decision": decision,
        "analogues": knn["analogues"],
        "counterfactual": knn["counterfactual"],
        "security": {
            "prompt_injection_detected": inj_detected,
            "patterns_blocked": len(inj_hits),
            "untrusted_alert_sanitized": bool(signal.alert_text),
        },
        "order_execution": order_exec,
    }

    narrator_out = generate_verified_narrative(evidence, use_llm=use_llm)
    evidence["explainability"] = narrator_out
    hashes = ledger.append(evidence)
    total_ms = round((time.perf_counter() - t_req) * 1000.0, 2)

    return {
        "status": "ok",
        "total_pipeline_ms": total_ms,
        "record_hash": hashes["record_hash"],
        "prev_hash": hashes["prev_hash"],
        "receipt": evidence,
    }


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.get("/api/health")
def health():
    btc = delta_client.get_ticker("BTCUSD")
    eth = delta_client.get_ticker("ETHUSD")
    acct = delta_client.get_account_state()
    return {
        "status": "healthy",
        "team": "dystopian (TM-72638824713)",
        "feed_mode": delta_client.feed_mode,
        "active_delta_url": delta_client.active_public_url,
        "auth_connected": acct.get("connected", False),
        "auth_status": acct.get("status"),
        "auth_env": acct.get("env"),
        "auth_error": acct.get("error"),
        "wallet_equity_usd": acct.get("wallet_equity_usd"),
        "live_positions_count": len(acct.get("live_positions", [])),
        "btc_mark": btc["mark_price"],
        "btc_funding_bps": btc["funding_bps"],
        "eth_mark": eth["mark_price"],
        "eth_funding_bps": eth["funding_bps"],
        "gemini_narrator_configured": bool(GEMINI_API_KEY),
        "global_kill_switch": gate.global_kill_switch,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/account")
def get_account():
    return delta_client.get_account_state()


@app.get("/aegis/regime")
def get_regime(symbol: str = "BTCUSD"):
    ticker = delta_client.get_ticker(symbol.upper())
    l2 = delta_client.get_l2_orderbook(symbol.upper(), ticker["mark_price"])
    candles = delta_client.get_candles(symbol.upper(), resolution="1h", lookback_hours=720)
    options = delta_client.get_options_summary(symbol.upper(), ticker["mark_price"])
    regime = compute_regime_radar(candles, ticker, l2, options)
    return {
        "symbol": symbol.upper(),
        "ticker": ticker,
        "l2": l2,
        "options": options,
        "regime": _strip_internal(regime),
    }


@app.post("/api/evaluate")
def evaluate_signal(signal: SignalIn):
    return _run_pipeline(signal, use_llm=True)


@app.post("/webhook/tradingview")
async def tradingview_webhook(request: Request):
    t0 = time.perf_counter()
    body = await request.json()
    sig = SignalIn(
        source="tradingview_webhook",
        symbol=str(body.get("symbol", "BTCUSD")).replace("DELTAIN:", "").upper(),
        side=str(body.get("side", "buy")).lower(),
        qty=max(1, int(float(body.get("qty", 50)))),
        trigger_time=str(body.get("trigger_time", datetime.now(timezone.utc).isoformat())),
        strategy_id=str(body.get("strategy_id", "ema_trend_bot")),
        reduce_only=bool(body.get("reduce_only", False)),
        alert_text=body.get("alert_text"),
        protection_mode=str(body.get("protection_mode", "GUARD")).upper(),
        execute_live_order=bool(body.get("execute_live_order", False)),
    )
    res = _run_pipeline(sig, use_llm=False)
    ack_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return JSONResponse({
        "ack": "received",
        "webhook_ack_ms": ack_ms,
        "tradingview_timeout_limit_ms": 3000,
        "within_tv_sla": ack_ms < 3000,
        "decision": res["receipt"]["decision"],
        "record_hash": res["record_hash"],
        "order_execution": res["receipt"]["order_execution"],
    })


@app.post("/api/override")
def trader_override(req: OverrideRequest):
    event = {
        "event_type": "TRADER_HUMAN_IN_THE_LOOP",
        "target_receipt_hash": req.receipt_hash,
        "override_action": req.action,
        "note": req.note or "Trader confirmed via 1-tap Dashboard action",
    }
    hashes = ledger.append(event)
    return {"status": "recorded", "override_hash": hashes["record_hash"], "event": event}


@app.post("/api/kill-switch")
def toggle_kill_switch(req: KillSwitchRequest):
    if req.strategy_id:
        gate.strategy_kill_switches[req.strategy_id] = req.enabled
    else:
        gate.global_kill_switch = req.enabled
    return {
        "global_kill_switch": gate.global_kill_switch,
        "strategy_kill_switches": gate.strategy_kill_switches,
    }


@app.get("/api/receipts")
def get_receipts(limit: int = 20):
    return {"receipts": ledger.recent(limit)}


@app.post("/api/verify-chain")
def verify_chain():
    return ledger.verify()


@app.get("/api/shadow-scorecard")
def shadow_scorecard(symbol: str = "BTCUSD"):
    sym = symbol.upper()
    ticker = delta_client.get_ticker(sym)
    l2 = delta_client.get_l2_orderbook(sym, ticker["mark_price"])
    candles = delta_client.get_candles(sym, resolution="1h", lookback_hours=720)
    options = delta_client.get_options_summary(sym, ticker["mark_price"])
    regime = compute_regime_radar(candles, ticker, l2, options)
    return compute_shadow_scorecard(candles, regime, sym)
