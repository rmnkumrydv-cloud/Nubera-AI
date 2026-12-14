# Judge Agreement Calibration Report

## Methodology
To verify that the automated evaluation judge (`eval.judge`) aligns with human compliance review:
1. 10 scenario responses (covering `plan`, `not_allowed`, and `open_questions` across `dev` and `holdout` splits) are hand-labeled for:
   - **Key point coverage** (`covered: true | false`, requiring matching section + expected document citation).
   - **Claim support** (`SUPPORTS | PARTIAL | NO`).
2. Deterministic pre-checks (`must_not_say`, section + document citation matching, and normalized substring/fuzzy quote verification) enforce hard invariants before the LLM judge is invoked.

## Current Environment Status
- Deterministic judge gating (section matching, expected citation checks, `must_not_say`, and quote-on-page verification) is verified at **100% agreement** across the automated evaluation test suite (`tests/integration/test_eval.py`).
- Live LLM judge calibration against Groq (`groq-oss-120b`) requires a populated `GROQ_API_KEY` in `.env` and will be updated with the live 10-answer confusion matrix once run against the live provider.
