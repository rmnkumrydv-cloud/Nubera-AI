# Manual Review — Gate G5 Example Scenarios (E1–E3)

> Note: Automated end-to-end verification in Gate G5 ran using the real 16-document hybrid status-aware retrieval index (`data/index/`) paired with the deterministic `fake_llm` server (`GROQ_API_KEY` is unset in the build environment). Once a live provider key is configured, re-run live review on the three example scenarios and update this log.

## E1 — Retail clients running Python strategies via broker API
- **Retrieved active sources:** Doc 01 (SEBI framework), Doc 03 (NSE implementation standards: static IP, OAuth/2FA, TOPS = 10 OPS, 5-yr audit trail), Doc 12 (Nov 2026 static IP restricted to tech-savvy retail investors + mandatory undertaking + penalties), Doc 07 (Client terms), Doc 11 (NNF para 8.1.12 no market orders, replacing Doc 10).
- **Pipeline checks:** `plan` >= 1 item, `open_questions` >= 1 item (how broker verifies client writes own code), 100% of returned quotes verified against raw PDF page text.

## E2 — Research Analyst selling black-box auto-executing strategy across brokers
- **Retrieved active sources:** Doc 01 (RA registration for black-box algo), Doc 09 Q4/Q5 (RA must empanel as algo provider; strategies run on brokers' servers), Doc 05 §14, Doc 03 §E, Doc 14 (RA Regulations 2026).
- **Pipeline checks:** Schema-valid `PlanResponse`, replaced Doc 13 excluded in favor of Doc 14, all quotes verified against raw PDF page text.

## E3 — Unregistered fintech placing orders via one shared broker API key
- **Retrieved active sources:** Doc 01 §I(d)/III (no open APIs, unique vendor-client API key + static IP), Doc 03, Doc 09 Q8, Doc 08 (empanelment ISO 27001:2022 provisional 3 months + half-yearly VAPT, overriding Doc 06 points 6 & 13).
- **Pipeline checks:** `not_allowed` + nearest compliant alternative populated, missing cyber circular (`2024/113`) surfaced into `open_questions`, Doc 06 point 6 excluded, all quotes verified against raw PDF page text.
