"""Central LLM router combining rate limits, budget, retries, fallbacks, breakers, and cache."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from planner.llm.adapters import AnthropicMessagesAdapter, OpenAIChatAdapter
from planner.llm.breaker import CircuitBreaker
from planner.llm.budget import (
    BudgetExceeded,
    BudgetLedger,
    RequestBudgetState,
    compute_cost_micro,
    micro_to_usd,
)
from planner.llm.cache import CachedLLMRecord, LLMCache, make_cache_key
from planner.llm.config import ModelConfig
from planner.llm.ratelimit import ModelLimiter, RateLimitWaitExceeded
from planner.llm.retry import (
    NON_RETRYABLE_4XX,
    RETRYABLE_STATUS_CODES,
    compute_backoff_s,
    parse_retry_after,
)
from planner.llm.tokens import estimate_messages_tokens, parse_json_payload
from planner.llm.types import LLMHTTPError
from planner.observe.logging import log_llm_call
from planner.observe.tracing import attach_llm_usage, infer_ls_provider, trace_block

logger = logging.getLogger(__name__)
TModel = TypeVar("TModel", bound=BaseModel)


class RateLimitedError(Exception):
    """Raised when all candidates hit rate limits or limiter deadline."""

    def __init__(self, message: str, retry_after_s: float = 1.0) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class UpstreamTimeoutError(Exception):
    """Raised when all candidate models time out."""


class UpstreamProviderError(Exception):
    """Raised when all candidate models fail due to upstream errors."""


@dataclass
class RoutedCallResult:
    """Result returned from LLMRouter.call() including cache & cost metadata."""

    text: str
    parsed: Any
    model_id: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cost_micro_usd: int
    cache_hit: bool
    original_cost_micro_usd: int


class LLMRouter:
    """Owns all upstream LLM calls (limiter, ledger, breaker, retries, fallback, cache)."""

    def __init__(
        self,
        models: dict[str, ModelConfig],
        client: httpx.AsyncClient,
        ledger: BudgetLedger,
        cache: LLMCache | None = None,
        headroom: float = 0.9,
        max_attempts_per_model: int = 2,
        cache_enabled: bool = True,
        clock: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.models = models
        self.client = client
        self.ledger = ledger
        self.cache = cache
        self.max_attempts_per_model = max(1, max_attempts_per_model)
        self.cache_enabled = cache_enabled and (cache is not None)
        self._clock = clock or time.monotonic
        self._sleep = sleep_fn or asyncio.sleep

        self._openai = OpenAIChatAdapter(client)
        self._anthropic = AnthropicMessagesAdapter(client)
        self.limiters: dict[str, ModelLimiter] = {
            mid: ModelLimiter.from_config(cfg, headroom=headroom, clock=clock, sleep_fn=sleep_fn)
            for mid, cfg in models.items()
        }
        self.breakers: dict[str, CircuitBreaker] = {
            mid: CircuitBreaker(clock=clock) for mid in models
        }
        self._model_caps: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _effective_max_out(
        cfg: ModelConfig, step: str, est_in: int, tpm_cap: int
    ) -> int:
        max_out = cfg.max_tokens_for_step(step)
        if (
            not cfg.has_explicit_max_tokens(step)
            and est_in + 800 <= tpm_cap < est_in + max_out
        ):
            return max(800, tpm_cap - est_in)
        return max_out

    def is_eligible(self, model_id: str, step: str, est_input_tokens: int) -> bool:
        cfg = self.models.get(model_id)
        limiter = self.limiters.get(model_id)
        if cfg is None or limiter is None:
            return False
        max_out = self._effective_max_out(cfg, step, est_input_tokens, limiter.tpm_cap)
        return limiter.worst_case_fits(est_input_tokens + max_out)

    def _adapter_for(self, cfg: ModelConfig) -> OpenAIChatAdapter | AnthropicMessagesAdapter:
        return self._openai if cfg.api == "openai" else self._anthropic

    async def call(
        self,
        step: str,
        messages: list[dict[str, str]],
        budget_ctx: RequestBudgetState,
        candidates: list[str],
        deadline: float,
        response_model: type[TModel] | None = None,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        prompt_version: str = "v1",
        bypass_cache: bool = False,
    ) -> RoutedCallResult:
        """Execute an LLM step with retries, fallback, rate limiting, budget checks, and caching."""
        last_error: Exception | None = None
        last_retry_after: float = 1.0
        saw_timeout = False
        saw_rate_limit = False
        saw_upstream_error = False

        # Reorder candidates only when primary wait is severe and a fallback is idle
        ordered_candidates = list(candidates)
        if len(ordered_candidates) > 1:
            primary_id = ordered_candidates[0]
            p_cfg = self.models.get(primary_id)
            p_lim = self.limiters.get(primary_id)
            p_brk = self.breakers.get(primary_id)
            rem_total = max(1.0, deadline - self._clock())
            if p_cfg and p_lim and p_brk and p_brk.allow_request():
                p_in = estimate_messages_tokens(
                    messages, margin=p_cfg.token_estimate_margin or 1.15
                )
                p_est = p_in + self._effective_max_out(p_cfg, step, p_in, p_lim.tpm_cap)
                p_wait = await p_lim.peek_wait(p_est)
                # Spill only when primary wait threatens deadline or exceeds queue threshold
                if p_wait > 58.0 or (p_wait > 2.0 and (rem_total - p_wait) < 30.0):
                    idle: list[str] = []
                    busy: list[str] = []
                    for mid in ordered_candidates:
                        mcfg = self.models.get(mid)
                        mlim = self.limiters.get(mid)
                        mbrk = self.breakers.get(mid)
                        if mcfg and mlim and mbrk and mbrk.is_open is False:
                            m_in = estimate_messages_tokens(
                                messages, margin=mcfg.token_estimate_margin or 1.15
                            )
                            m_est = m_in + self._effective_max_out(
                                mcfg, step, m_in, mlim.tpm_cap
                            )
                            if (
                                mlim.worst_case_fits(m_est)
                                and await mlim.peek_wait(m_est) <= 2.0
                            ):
                                idle.append(mid)
                                continue
                        busy.append(mid)
                    if idle:
                        ordered_candidates = [*idle, *busy]

        for cand_idx, model_id in enumerate(ordered_candidates):
            cfg = self.models.get(model_id)
            if cfg is None:
                continue
            fallback_used = model_id != candidates[0]
            breaker = self.breakers[model_id]
            limiter = self.limiters[model_id]

            if not breaker.allow_request():
                last_error = UpstreamProviderError(f"Circuit breaker open for {model_id}")
                continue

            margin = cfg.token_estimate_margin or 1.15
            est_in = estimate_messages_tokens(messages, margin=margin)
            max_out = self._effective_max_out(cfg, step, est_in, limiter.tpm_cap)
            worst_tokens = est_in + max_out

            if not limiter.worst_case_fits(worst_tokens):
                logger.warning(
                    "Skipping (%s, %s): worst-case tokens %d exceed TPM cap %d",
                    model_id,
                    step,
                    worst_tokens,
                    limiter.tpm_cap,
                )
                last_error = UpstreamProviderError(
                    f"{model_id} TPM cap {limiter.tpm_cap} < worst-case {worst_tokens}"
                )
                continue

            cache_key = (
                make_cache_key(cfg, step, prompt_version, messages, max_out, json_schema)
                if (self.cache_enabled and not bypass_cache and self.cache is not None)
                else None
            )

            # Fast path on cache hit: zero actual spend and zero RPM/TPM consumed
            if cache_key is not None and self.cache is not None:
                cached = self.cache.get(cache_key)
                if cached is not None:
                    parsed_cached = self._validate_output(cached.text, response_model)
                    if parsed_cached is not None or response_model is None:
                        orig_micro = compute_cost_micro(
                            cfg, cached.input_tokens, cached.output_tokens
                        )
                        budget_ctx.models_used.append((step, model_id))
                        log_llm_call(
                            request_id=budget_ctx.request_id,
                            model=model_id,
                            step=step,
                            attempt=0,
                            status="cache_hit",
                            input_tokens=cached.input_tokens,
                            output_tokens=cached.output_tokens,
                            cost_usd=0.0,
                            latency_ms=cached.latency_ms,
                            fallback_used=fallback_used,
                            cache_hit=True,
                        )
                        return RoutedCallResult(
                            text=cached.text,
                            parsed=parsed_cached,
                            model_id=model_id,
                            input_tokens=cached.input_tokens,
                            output_tokens=cached.output_tokens,
                            latency_ms=cached.latency_ms,
                            cost_micro_usd=0,
                            cache_hit=True,
                            original_cost_micro_usd=orig_micro,
                        )

            adapter = self._adapter_for(cfg)
            caps = self._model_caps.setdefault(
                model_id,
                {
                    "override_rf": None,
                    "include_temperature": True,
                    "token_param_name": "max_tokens",
                },
            )
            model_unhealthy = False
            has_more_candidates = cand_idx + 1 < len(ordered_candidates)

            attempt = 0
            param_adaptations = 0
            while attempt < self.max_attempts_per_model:
                now = self._clock()
                remaining = deadline - now
                if remaining <= 0:
                    saw_timeout = True
                    last_error = UpstreamTimeoutError("Request deadline exceeded")
                    break

                try:
                    ticket = await limiter.acquire(worst_tokens, deadline=deadline)
                except RateLimitWaitExceeded as exc:
                    saw_rate_limit = True
                    last_retry_after = max(last_retry_after, exc.retry_after)
                    last_error = exc
                    break

                worst_cost = compute_cost_micro(cfg, est_in, max_out)
                res = await self.ledger.reserve(budget_ctx, worst_cost)

                provider = infer_ls_provider(cfg.api, cfg.base_url)
                try:
                    rem_after_wait = max(0.1, deadline - self._clock())
                    call_timeout = min(cfg.timeout_s, rem_after_wait)
                    if has_more_candidates and rem_after_wait > 4.0:
                        call_timeout = min(call_timeout, max(2.0, rem_after_wait * 0.55))
                    with trace_block(
                        name=f"llm:{provider}",
                        run_type="llm",
                        inputs={"model": cfg.model, "step": step},
                        metadata={"ls_provider": provider, "ls_model_name": cfg.model},
                    ) as llm_run:
                        llm_res = await adapter.complete(
                            model=cfg,
                            messages=messages,
                            max_tokens=max_out,
                            timeout_s=call_timeout,
                            json_schema=json_schema,
                            schema_name=schema_name,
                            override_response_format=caps["override_rf"],
                            include_temperature=bool(caps["include_temperature"]),
                            token_param_name=str(caps["token_param_name"]),
                        )
                        attach_llm_usage(
                            llm_run,
                            provider=provider,
                            model_name=cfg.model,
                            input_tokens=llm_res.input_tokens,
                            output_tokens=llm_res.output_tokens,
                        )
                except LLMHTTPError as exc:
                    await self.ledger.release(budget_ctx, res)
                    log_llm_call(
                        request_id=budget_ctx.request_id,
                        model=model_id,
                        step=step,
                        attempt=attempt + 1,
                        status=f"http_{exc.status_code}",
                        fallback_used=fallback_used,
                        detail=exc.message,
                    )
                    if exc.status_code == 400 and param_adaptations < 3:
                        err_low = f"{exc.message} {exc.body}".lower()
                        adapted = False
                        if (
                            "max_completion_tokens" in err_low
                            and caps["token_param_name"] != "max_completion_tokens"
                        ):
                            caps["token_param_name"] = "max_completion_tokens"
                            adapted = True
                        if "temperature" in err_low and caps["include_temperature"]:
                            caps["include_temperature"] = False
                            adapted = True
                        if caps["override_rf"] != "none" and (
                            not adapted
                            or any(
                                kw in err_low
                                for kw in (
                                    "response_format",
                                    "json_schema",
                                    "json_object",
                                    "prefill",
                                    "assistant",
                                )
                            )
                        ):
                            caps["override_rf"] = "none"
                            adapted = True
                        if adapted:
                            logger.warning(
                                "Model %s returned 400; adapting params (%s) and retrying",
                                model_id,
                                caps,
                            )
                            await limiter.release(ticket)
                            param_adaptations += 1
                            continue
                    if exc.status_code in NON_RETRYABLE_4XX:
                        logger.error(
                            "Non-retryable %d from %s: %s",
                            exc.status_code,
                            model_id,
                            exc.message,
                        )
                        saw_upstream_error = True
                        model_unhealthy = True
                        last_error = exc
                        break
                    if exc.status_code == 429:
                        saw_rate_limit = True
                        ra = parse_retry_after(exc.headers) or 1.0
                        last_retry_after = max(last_retry_after, ra)
                        await limiter.block_until(self._clock() + ra)
                        last_error = exc
                        if attempt + 1 < self.max_attempts_per_model:
                            delay = compute_backoff_s(attempt, retry_after=ra)
                            if self._clock() + delay < deadline:
                                await self._sleep(delay)
                                attempt += 1
                                continue
                        break
                    if exc.status_code in RETRYABLE_STATUS_CODES:
                        saw_upstream_error = True
                        last_error = exc
                        if attempt + 1 < self.max_attempts_per_model:
                            delay = compute_backoff_s(attempt)
                            if self._clock() + delay < deadline:
                                await self._sleep(delay)
                                attempt += 1
                                continue
                        model_unhealthy = True
                        break
                    saw_upstream_error = True
                    last_error = exc
                    model_unhealthy = True
                    break
                except (httpx.TimeoutException, TimeoutError) as exc:
                    if isinstance(exc, httpx.ConnectTimeout):
                        await self.ledger.release(budget_ctx, res)
                        await limiter.release(ticket)
                    else:
                        timeout_cost = compute_cost_micro(cfg, est_in, 0)
                        await self.ledger.commit(
                            req=budget_ctx,
                            res=res,
                            model_id=model_id,
                            step=f"{step}:timeout",
                            input_tokens=est_in,
                            output_tokens=0,
                            actual_micro=timeout_cost,
                            record_model_used=False,
                        )
                    log_llm_call(
                        request_id=budget_ctx.request_id,
                        model=model_id,
                        step=step,
                        attempt=attempt + 1,
                        status="timeout",
                        fallback_used=fallback_used,
                        detail=str(exc),
                    )
                    saw_timeout = True
                    last_error = exc
                    # Fail over immediately when a model hangs instead of retrying 30s again
                    model_unhealthy = True
                    break
                except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.HTTPError) as exc:
                    await self.ledger.release(budget_ctx, res)
                    await limiter.release(ticket)
                    log_llm_call(
                        request_id=budget_ctx.request_id,
                        model=model_id,
                        step=step,
                        attempt=attempt + 1,
                        status="network_error",
                        fallback_used=fallback_used,
                        detail=str(exc),
                    )
                    saw_upstream_error = True
                    last_error = exc
                    if attempt + 1 < self.max_attempts_per_model:
                        delay = compute_backoff_s(attempt)
                        if self._clock() + delay < deadline:
                            await self._sleep(delay)
                            attempt += 1
                            continue
                    model_unhealthy = True
                    break
                except BaseException:
                    await self.ledger.release(budget_ctx, res)
                    raise

                # Provider call succeeded: settle limiter + commit actual spend
                await limiter.sync_from_headers(llm_res.headers)
                await limiter.settle(ticket, llm_res.input_tokens + llm_res.output_tokens)
                actual_micro = compute_cost_micro(cfg, llm_res.input_tokens, llm_res.output_tokens)
                await self.ledger.commit(
                    req=budget_ctx,
                    res=res,
                    model_id=model_id,
                    step=step,
                    input_tokens=llm_res.input_tokens,
                    output_tokens=llm_res.output_tokens,
                    actual_micro=actual_micro,
                )

                total_in = llm_res.input_tokens
                total_out = llm_res.output_tokens
                total_lat = llm_res.latency_ms
                total_cost = actual_micro
                final_text = llm_res.text

                parsed = self._validate_output(final_text, response_model)
                if response_model is not None and parsed is None:
                    # 1 repair call on the same model
                    repair_msgs = [
                        *messages,
                        {"role": "assistant", "content": final_text},
                        {
                            "role": "user",
                            "content": (
                                "Your previous output was invalid JSON or failed validation. "
                                "Return ONLY a valid JSON object matching the required schema."
                            ),
                        },
                    ]
                    rep_est = estimate_messages_tokens(repair_msgs, margin=margin)
                    if limiter.worst_case_fits(rep_est + max_out):
                        try:
                            rep_ticket = await limiter.acquire(rep_est + max_out, deadline=deadline)
                            rep_res = await self.ledger.reserve(
                                budget_ctx, compute_cost_micro(cfg, rep_est, max_out)
                            )
                            try:
                                rep_timeout = min(
                                    cfg.timeout_s, max(0.1, deadline - self._clock())
                                )
                                rep_llm = await adapter.complete(
                                    model=cfg,
                                    messages=repair_msgs,
                                    max_tokens=max_out,
                                    timeout_s=rep_timeout,
                                    json_schema=json_schema,
                                    schema_name=schema_name,
                                    override_response_format=caps["override_rf"],
                                    include_temperature=bool(caps["include_temperature"]),
                                    token_param_name=str(caps["token_param_name"]),
                                )
                            except (httpx.TimeoutException, TimeoutError):
                                if isinstance(rep_res, object):
                                    rep_to_cost = compute_cost_micro(cfg, rep_est, 0)
                                    await self.ledger.commit(
                                        req=budget_ctx,
                                        res=rep_res,
                                        model_id=model_id,
                                        step=f"{step}:repair:timeout",
                                        input_tokens=rep_est,
                                        output_tokens=0,
                                        actual_micro=rep_to_cost,
                                        record_model_used=False,
                                    )
                                raise
                            except BaseException:
                                await self.ledger.release(budget_ctx, rep_res)
                                raise
                            await limiter.settle(
                                rep_ticket, rep_llm.input_tokens + rep_llm.output_tokens
                            )
                            rep_cost = compute_cost_micro(
                                cfg, rep_llm.input_tokens, rep_llm.output_tokens
                            )
                            await self.ledger.commit(
                                req=budget_ctx,
                                res=rep_res,
                                model_id=model_id,
                                step=f"{step}:repair",
                                input_tokens=rep_llm.input_tokens,
                                output_tokens=rep_llm.output_tokens,
                                actual_micro=rep_cost,
                            )
                            final_text = rep_llm.text
                            total_in += rep_llm.input_tokens
                            total_out += rep_llm.output_tokens
                            total_lat += rep_llm.latency_ms
                            total_cost += rep_cost
                            parsed = self._validate_output(final_text, response_model)
                        except BudgetExceeded:
                            raise
                        except RateLimitWaitExceeded as rl_exc:
                            saw_rate_limit = True
                            last_retry_after = max(last_retry_after, rl_exc.retry_after)
                            last_error = rl_exc
                            break
                        except Exception as rep_exc:
                            last_error = rep_exc
                            parsed = None

                if response_model is not None and parsed is None:
                    log_llm_call(
                        request_id=budget_ctx.request_id,
                        model=model_id,
                        step=step,
                        attempt=attempt + 1,
                        status="invalid_json",
                        input_tokens=total_in,
                        output_tokens=total_out,
                        cost_usd=micro_to_usd(total_cost),
                        latency_ms=total_lat,
                        fallback_used=fallback_used,
                        cache_hit=False,
                    )
                    saw_upstream_error = True
                    last_error = ValueError(f"Model {model_id} produced invalid schema output")
                    if attempt + 1 < self.max_attempts_per_model and self._clock() < deadline:
                        attempt += 1
                        continue
                    model_unhealthy = True
                    break

                breaker.success()
                log_llm_call(
                    request_id=budget_ctx.request_id,
                    model=model_id,
                    step=step,
                    attempt=attempt + 1,
                    status="ok",
                    input_tokens=total_in,
                    output_tokens=total_out,
                    cost_usd=micro_to_usd(total_cost),
                    latency_ms=total_lat,
                    fallback_used=fallback_used,
                    cache_hit=False,
                )
                if cache_key is not None and self.cache is not None:
                    self.cache.put(
                        cache_key,
                        CachedLLMRecord(
                            text=final_text,
                            model_id=model_id,
                            step=step,
                            input_tokens=total_in,
                            output_tokens=total_out,
                            latency_ms=total_lat,
                        ),
                    )
                return RoutedCallResult(
                    text=final_text,
                    parsed=parsed,
                    model_id=model_id,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    latency_ms=total_lat,
                    cost_micro_usd=total_cost,
                    cache_hit=False,
                    original_cost_micro_usd=total_cost,
                )

            if model_unhealthy:
                breaker.failure()

        if saw_rate_limit and not saw_upstream_error:
            raise RateLimitedError(
                f"All candidate models rate-limited for step '{step}': {last_error}",
                retry_after_s=last_retry_after,
            )
        if saw_timeout and not saw_upstream_error:
            raise UpstreamTimeoutError(
                f"All candidate models timed out for step '{step}': {last_error}"
            )
        if saw_rate_limit:
            raise RateLimitedError(
                f"All candidate models failed or rate-limited for step '{step}': {last_error}",
                retry_after_s=last_retry_after,
            )
        raise UpstreamProviderError(
            f"All candidate models failed for step '{step}': {last_error}"
        )

    @staticmethod
    def _validate_output(text: str, response_model: type[TModel] | None) -> Any:
        if response_model is None:
            return None
        try:
            payload = parse_json_payload(text)
            return response_model.model_validate(payload)
        except (ValueError, ValidationError):
            return None
