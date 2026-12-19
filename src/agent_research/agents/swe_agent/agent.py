"""SWE-agent DefaultAgent subclass integrating Ledger budgets, ContextPipeline, GEPA, and neutral stops."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import time
from typing import Any

from jinja2 import Template
import litellm
from swerex.exceptions import BashIncorrectSyntaxError, CommandTimeoutError, SwerexException
from tenacity import RetryError

from agent_research.agents.base import ExitStatus, StopDecision
from agent_research.agents.swe_agent.model import ResearchSweModel
from agent_research.common.llm import DeadlineExceeded
from agent_research.optimizations.context_management import (
    ContextManagementConfig,
    ContextPipeline,
    ContextWindowExceededError as ResearchContextWindowExceededError,
    CostLimitExceededError as ResearchCostLimitExceededError,
    context_provenance,
    input_limit,
    summary_usage_entry,
)
from sweagent.agent.agents import (
    EXIT_FORFEIT_TOKEN,
    RETRY_WITHOUT_OUTPUT_TOKEN,
    RETRY_WITH_OUTPUT_TOKEN,
    DefaultAgent,
    TemplateConfig,
    _BlockedActionError,
    _ExitForfeit,
    _RetryWithoutOutput,
    _RetryWithOutput,
    _TotalExecutionTimeExceeded,
)
from sweagent.agent.history_processors import DefaultHistoryProcessor, HistoryProcessor
from sweagent.agent.problem_statement import ProblemStatement, ProblemStatementConfig
from sweagent.environment.swe_env import SWEEnv
from sweagent.exceptions import (
    ContentPolicyViolationError,
    ContextWindowExceededError as SweContextWindowExceededError,
    CostLimitExceededError as SweCostLimitExceededError,
    FormatError,
    TotalCostLimitExceededError,
)
from sweagent.tools.tools import ToolHandler
from sweagent.types import AgentRunResult, StepOutput


class _AgentStopError(Exception):
    """Internal control-flow wrapper carrying a finalized stop status and exit messages."""

    def __init__(self, status: str, messages: list[dict[str, Any]], submission: str = ""):
        self.status = status
        self.messages = messages
        self.submission = submission
        super().__init__(status)


class ResearchSweDefaultAgent(DefaultAgent):
    """DefaultAgent subclass implementing Ledger with raw history/chat_messages separation."""

    def __init__(
        self,
        *,
        templates: TemplateConfig,
        tools: ToolHandler,
        history_processors: list[HistoryProcessor] | None = None,
        model: ResearchSweModel,
        max_requeries: int = 3,
        step_limit: int = 0,
        cost_limit: float = 0.0,
        wall_time_limit_seconds: int = 0,
        max_consecutive_format_errors: int = 3,
        context_options: dict[str, Any] | None = None,
        max_input_tokens: int | None = None,
        prompts: dict[str, Any] | None = None,
        gepa=None,
        skillopt=None,
        extra_template_vars: dict[str, Any] | None = None,
        raw_traj_path=None,
        name: str = "main",
    ):
        if max_consecutive_format_errors < 0:
            raise ValueError("max_consecutive_format_errors must be nonnegative")
        effective_requeries = max_consecutive_format_errors if max_consecutive_format_errors > 0 else max_requeries
        super().__init__(
            templates=templates,
            tools=tools,
            history_processors=history_processors if history_processors is not None else [DefaultHistoryProcessor()],
            model=model,
            max_requeries=effective_requeries,
            name=name,
        )
        self.step_limit = int(step_limit or 0)
        self.cost_limit = float(cost_limit or 0.0)
        self.wall_time_limit_seconds = int(wall_time_limit_seconds or 0)
        self.max_consecutive_format_errors = int(max_consecutive_format_errors)
        self.n_calls = 0
        self.cost = 0.0
        self._start_time = time.time()
        self.chat_messages: list[dict[str, Any]] = []
        self._extra_template_vars = dict(extra_template_vars or {})
        self._raw_traj_path = raw_traj_path

        self.prompts = deepcopy(prompts or {})
        self.gepa = gepa
        self.skillopt = skillopt
        self.context_options = (
            ContextManagementConfig.model_validate(context_options)
            if context_options is not None
            else None
        )
        self.pipeline: ContextPipeline | None = None
        self.max_input_tokens: int | None = None
        self.summary_usage: list[dict[str, Any]] = []
        self.summary_costs: list[dict[str, Any]] = []
        self.context_requests: list[dict[str, Any]] = []
        if self.context_options is not None:
            self.max_input_tokens = input_limit({"max_input_tokens": max_input_tokens})
            self.pipeline = ContextPipeline(
                last_n=self.context_options.last_n_observations,
                compaction=self.context_options.context_compaction,
                max_input_tokens=self.max_input_tokens,
                count_tokens=self.model.count_tokens,
                summarize=self.summarize_context,
                logger=self.logger,
                summary_instruction=self.prompts.get("summary_instruction"),
                observation_truncation=self.context_options.observation_truncation,
            )

    # Ledger protocol
    # ---------------

    def check_budget(self) -> None:
        if (0 < self.step_limit <= self.n_calls) or (0 < self.cost_limit <= self.cost):
            raise ResearchCostLimitExceededError("Agent model-call/cost budget exhausted")
        if 0 < self.wall_time_limit_seconds <= int(time.time() - self._start_time):
            raise ResearchCostLimitExceededError("Agent wall-time budget exhausted", reason="time")

    def reserve(self, kind: str) -> None:
        del kind
        self.check_budget()
        self.n_calls += 1

    def charge(self, cost: float) -> None:
        self.cost += float(cost)

    def summarize_context(self, prompt: str, max_tokens: int) -> str:
        self.reserve("summary")
        try:
            response, cost_info = self.model.summarize_request(prompt, max_tokens)
        except DeadlineExceeded as error:
            raise ResearchCostLimitExceededError(str(error), reason="time") from error
        content, entry = summary_usage_entry(self.model.config.name, prompt, response, cost_info)
        self.summary_usage.append(entry)
        self.summary_costs.append(cost_info)
        self.charge(cost_info["cost"])
        return content

    # Setup & templates
    # -----------------

    def _get_format_dict(self, **kwargs: Any) -> dict[str, Any]:
        base = super()._get_format_dict(**kwargs)
        for key, value in self._extra_template_vars.items():
            base.setdefault(key, value)
        return base

    def setup(
        self,
        env: SWEEnv,
        problem_statement: ProblemStatement | ProblemStatementConfig,
        output_dir=None,
    ) -> None:
        self._start_time = time.time()
        self.n_calls = 0
        self.cost = 0.0
        self.chat_messages = []
        super().setup(env, problem_statement, output_dir=output_dir)
        if self._raw_traj_path is not None:
            self.traj_path = self._raw_traj_path
        reset_metrics = getattr(env.deployment, "reset_execution_metrics", None)
        if callable(reset_metrics):
            reset_metrics()
        for item in self.history:
            self.chat_messages.append({"role": item["role"], "content": item["content"]})

    def save_trajectory(self) -> None:
        if self.traj_path is None:
            return
        data = self.get_trajectory_data()
        data["info"]["model_stats"] = {"instance_cost": self.cost, "api_calls": self.n_calls}
        self.traj_path.parent.mkdir(parents=True, exist_ok=True)
        self.traj_path.write_text(json.dumps(data, indent=2))

    def context_info(self) -> dict[str, Any] | None:
        if self.pipeline is None or self.context_options is None:
            return None
        return {
            "configuration": self.context_options.model_dump(),
            "context_compaction": self.pipeline.compactor.events if self.pipeline.compactor else [],
            "observation_truncation": deepcopy(self.pipeline.truncator.events),
            "context_requests": deepcopy(self.context_requests),
            "summary_usage": deepcopy(self.summary_usage),
            "max_input_tokens": self.max_input_tokens,
            "max_output_tokens": self.model.max_output_tokens,
            "source": context_provenance(),
        }

    def gepa_info(self) -> dict[str, Any] | None:
        if self.gepa is None:
            return None
        return {"exposure_log": list(self.gepa.log)}

    def skillopt_info(self) -> dict[str, Any] | None:
        if self.skillopt is None:
            return None
        return self.skillopt.serialize()

    # Context & outbound model queries
    # --------------------------------

    def _stop_error_from(
        self,
        error: ResearchContextWindowExceededError
        | ResearchCostLimitExceededError
        | SweContextWindowExceededError
        | SweCostLimitExceededError
        | DeadlineExceeded,
    ) -> _AgentStopError:
        if isinstance(error, DeadlineExceeded):
            extra: dict[str, Any] = {"exit_status": ExitStatus.TIME_EXCEEDED.value, "submission": ""}
            if self.pipeline is not None:
                extra["baseline_exit_reason"] = "exit_time"
            return _AgentStopError(
                ExitStatus.TIME_EXCEEDED.value,
                [{"role": "exit", "content": str(error), "extra": extra}],
            )
        is_time = isinstance(error, ResearchCostLimitExceededError) and error.reason == "time"
        status = ExitStatus.TIME_EXCEEDED.value if is_time else ExitStatus.LIMITS_EXCEEDED.value
        extra = {"exit_status": status, "submission": ""}
        if self.pipeline is not None:
            if isinstance(error, (ResearchContextWindowExceededError, SweContextWindowExceededError)):
                reason = "exit_context"
            elif is_time:
                reason = "exit_time"
            else:
                reason = "exit_cost_or_calls"
            extra["baseline_exit_reason"] = reason
            content = str(error)
        else:
            content = status
        return _AgentStopError(status, [{"role": "exit", "content": content, "extra": extra}])

    def _query_model_with_context(self, fallback_history: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Prepare outbound context, reserve budget AFTER summaries, and query the model."""
        try:
            self.check_budget()
            if self.pipeline is not None:
                if self.gepa:
                    self.gepa.before_prepare(self.chat_messages)
                if self.skillopt:
                    self.skillopt.before_prepare(self.chat_messages)
                prepared = self.pipeline.prepare(self.chat_messages)
            elif self.gepa or self.skillopt:
                if self.gepa:
                    self.gepa.before_prepare(self.chat_messages)
                if self.skillopt:
                    self.skillopt.before_prepare(self.chat_messages)
                prepared = self.chat_messages
            else:
                prepared = fallback_history

            # Summary requests share the call/cost/wall-time budget and were counted above.
            self.check_budget()
            self.n_calls += 1

            if self.pipeline is None:
                tools = self.model.tool_schemas if self.model.tools.use_function_calling else None
                if self.gepa:
                    outbound = self.gepa.outbound(prepared)
                    self.gepa.audit(self.model.prepare_messages_for_api(outbound), tools=tools)
                    prepared = outbound
                if self.skillopt:
                    outbound = self.skillopt.outbound(prepared)
                    self.skillopt.audit(self.model.prepare_messages_for_api(outbound))
                    prepared = outbound
                output = self.model.query(prepared)
                return output, prepared

            current = prepared
            for attempt in range(2):
                outbound = self.gepa.outbound(current) if self.gepa else current
                outbound = self.skillopt.outbound(outbound) if self.skillopt else outbound
                api_msgs = self.model.prepare_messages_for_api(outbound)
                if self.gepa:
                    self.gepa.audit(
                        api_msgs,
                        tools=self.model.tool_schemas if self.model.tools.use_function_calling else None,
                    )
                if self.skillopt:
                    self.skillopt.audit(api_msgs)
                self.context_requests.append(
                    self.pipeline.request_record(
                        current, api_msgs, bool(attempt), self.model.count_tokens(outbound)
                    )
                )
                try:
                    output = self.model.query(outbound)
                    return output, outbound
                except litellm.ContextWindowExceededError:
                    if attempt or self.pipeline.compactor is None:
                        raise ResearchContextWindowExceededError("Model rejected the compressed context") from None
                    current = self.pipeline.after_rejection(current)
            raise AssertionError("unreachable")
        except (
            ResearchContextWindowExceededError,
            ResearchCostLimitExceededError,
            SweContextWindowExceededError,
            SweCostLimitExceededError,
            DeadlineExceeded,
        ) as error:
            raise self._stop_error_from(error) from error

    # Execution & step handling
    # -------------------------

    def _runtime_observation_meta(self) -> dict[str, Any]:
        """Read the latest runtime observation metadata (exit code, timeouts, archive) if exposed."""
        if self._env is None:
            return {}
        runtime = getattr(self._env.deployment, "runtime", None)
        if runtime is None:
            return {}
        result = getattr(runtime, "last_execution_result", None)
        if not isinstance(result, dict):
            return {}
        return {
            "raw_output": result.get("output", ""),
            "exit_code": result.get("returncode"),
            "exception_info": result.get("exception_info", ""),
            "extra": dict(result.get("extra") or {}),
        }

    def _render_observation_text(self, observation: str, meta: dict[str, Any], state: dict[str, str]) -> str:
        elided_chars = 0
        extra = meta.get("extra") or {}
        returncode = meta.get("exit_code")
        if observation.strip() == "":
            templates = [self.templates.next_step_no_output_template]
        elif len(observation) > self.templates.max_observation_length and not extra.get("observation_artifact"):
            templates = [self.templates.next_step_truncated_observation_template]
            elided_chars = len(observation) - self.templates.max_observation_length
        elif returncode not in (None, 0) and "next_step_error_template" in self.prompts:
            templates = [self.prompts["next_step_error_template"]]
        else:
            templates = [self.templates.next_step_template]
        format_dict = self._get_format_dict(
            observation=observation,
            elided_chars=elided_chars,
            max_observation_length=self.templates.max_observation_length,
            returncode=returncode,
            **state,
        )
        return "\n".join(Template(t).render(**format_dict) for t in templates)

    def handle_action(self, step: StepOutput) -> StepOutput:
        if self.tools.should_block_action(step.action):
            raise _BlockedActionError()

        if step.action.strip() == "exit":
            self.logger.info("Exiting agent")
            step.done = True
            step.observation = "Exited"
            step.exit_status = "exit_command"
            assert self._env is not None
            step.state = self.tools.get_state(env=self._env)
            return step

        assert self._env is not None
        self._chook.on_action_started(step=step)
        execution_t0 = time.perf_counter()
        run_action: str = self.tools.guard_multiline_input(step.action).strip()
        try:
            step.observation = self._env.communicate(
                input=run_action,
                timeout=self.tools.config.execution_timeout,
                check="raise" if self._always_require_zero_exit_code else "ignore",
            )
        except StopDecision as decision:
            step.execution_time = time.perf_counter() - execution_t0
            self._total_execution_time += step.execution_time
            messages = deepcopy(list(decision.messages))
            for item in messages:
                if item.get("role") == "tool" and not item.get("tool_call_id") and step.tool_call_ids:
                    item["tool_call_id"] = step.tool_call_ids[0]
            first_obs = messages[0].get("content", "") if messages else ""
            step.observation = first_obs
            step.done = True
            step.exit_status = decision.status.value
            step.submission = ""
            step.extra_info["stop_reason"] = decision.reason
            step.extra_info["stop_messages"] = messages
            return step
        except CommandTimeoutError:
            self._n_consecutive_timeouts += 1
            if self._n_consecutive_timeouts >= self.tools.config.max_consecutive_execution_timeouts:
                msg = "Exiting agent due to too many consecutive execution timeouts"
                self.logger.critical(msg)
                step.execution_time = time.perf_counter() - execution_t0
                self._total_execution_time += step.execution_time
                raise
            try:
                self._env.interrupt_session()
            except Exception as f:
                self.logger.exception("Failed to interrupt session after command timeout: %s", f, exc_info=True)
                step.execution_time = time.perf_counter() - execution_t0
                self._total_execution_time += step.execution_time
                raise
            step.observation = Template(self.templates.command_cancelled_timeout_template).render(
                **self._get_format_dict(),
                timeout=self.tools.config.execution_timeout,
                command=run_action,
            )
        else:
            self._n_consecutive_timeouts = 0

        obs_meta = self._runtime_observation_meta()
        step.extra_info["observation_meta"] = obs_meta
        step.execution_time = time.perf_counter() - execution_t0
        self._total_execution_time += step.execution_time
        self._chook.on_action_executed(step=step)
        step.state = self.tools.get_state(env=self._env)

        if RETRY_WITH_OUTPUT_TOKEN in step.observation:
            step.observation = step.observation.replace(RETRY_WITH_OUTPUT_TOKEN, "")
            raise _RetryWithOutput()
        if RETRY_WITHOUT_OUTPUT_TOKEN in step.observation:
            step.observation = step.observation.replace(RETRY_WITHOUT_OUTPUT_TOKEN, "")
            raise _RetryWithoutOutput()
        if EXIT_FORFEIT_TOKEN in step.observation:
            raise _ExitForfeit()

        step = self.handle_submission(step)
        if step.done and step.exit_status == "submitted":
            step.exit_status = ExitStatus.SUBMITTED.value
            # Extract optional submission payload after <<SWE_AGENT_SUBMISSION>> if present.
            if step.submission is None:
                marker = "<<SWE_AGENT_SUBMISSION>>"
                if marker in step.observation:
                    after = step.observation.split(marker, 1)[1]
                    if after.startswith("\n"):
                        after = after[1:]
                    step.submission = after
                else:
                    step.submission = ""
        return step

    def forward(self, history: list[dict[str, str]]) -> StepOutput:
        if self._total_execution_time > self.tools.config.total_execution_timeout:
            raise _TotalExecutionTimeExceeded()

        step = StepOutput()
        self.model.last_response_record = None
        output, queried_history = self._query_model_with_context(history)
        step.query = deepcopy(queried_history)
        last_record = self.model.last_response_record
        if last_record is not None:
            self.charge(last_record["cost_info"]["cost"])
        try:
            self._chook.on_model_query(messages=queried_history, agent=self.name)
            step.output = output["message"]
            step.thought, step.action = self.tools.parse_actions(output)
            step.thinking_blocks = output.get("thinking_blocks", [])
            step.reasoning_content = output.get("reasoning_content")
            step.reasoning_text = output.get("reasoning_text")
            step.reasoning_items = output.get("reasoning_items")
            step.reasoning_details = output.get("reasoning_details")
            if output.get("tool_calls") is not None:
                step.tool_call_ids = [call["id"] for call in output["tool_calls"]]
                step.tool_calls = output["tool_calls"]
            self.logger.info(f"💭 THOUGHT\n{step.thought}\n\n🎬 ACTION\n{step.action.strip()}")
            self._chook.on_actions_generated(step=step)
            return self.handle_action(step)
        except Exception as e:
            if step.action == step.thought == "":
                step.thought = step.output
            e.step = step  # type: ignore[attr-defined]
            raise

    def forward_with_handling(self, history: list[dict[str, str]]) -> StepOutput:
        def handle_error_with_autosubmission(exit_status: str, message: str) -> StepOutput:
            self.logger.warning(message)
            return self.attempt_autosubmission_after_error(
                StepOutput(thought=message, exit_status=exit_status, output=message, done=True)
            )

        def handle_error_with_retry(exception: Exception, template: str, n_requeries: int) -> list[dict[str, str]]:
            self.logger.warning("Requerying model after %s (%dth requery)", type(exception).__name__, n_requeries)
            step: StepOutput = getattr(exception, "step", StepOutput())
            self.add_step_to_trajectory(step)
            exception_message = getattr(exception, "message", "")
            if not exception_message:
                try:
                    exception_message = exception.args[0]
                except (IndexError, AttributeError):
                    pass
            next_history = self.get_model_requery_history(
                error_template=template,
                **step.to_template_format_dict(),
                **getattr(exception, "extra_info", {}),
                exception_message=exception_message,
            )
            if self.model.last_response_record is not None:
                self.chat_messages.append(deepcopy(self.model.last_response_record["chat_message"]))
            rendered_error = next_history[-1]["content"] if next_history else str(exception)
            self.chat_messages.append(
                {
                    "role": "user",
                    "content": rendered_error,
                    "extra": {
                        "interrupt_type": "FormatError" if isinstance(exception, FormatError) else type(exception).__name__,
                    },
                }
            )
            return next_history

        n_format_fails = 0
        while self.max_consecutive_format_errors == 0 or n_format_fails < self.max_consecutive_format_errors:
            try:
                return self.forward(history)
            except (KeyboardInterrupt, EOFError, TotalCostLimitExceededError, _AgentStopError):
                raise
            except FormatError as e:
                n_format_fails += 1
                history = handle_error_with_retry(
                    exception=e,
                    template=self.tools.config.format_error_template,
                    n_requeries=n_format_fails,
                )
            except _BlockedActionError as e:
                n_format_fails += 1
                history = handle_error_with_retry(
                    exception=e,
                    template=self.tools.config.filter.blocklist_error_template,
                    n_requeries=n_format_fails,
                )
            except ContentPolicyViolationError:
                self.logger.warning("Content policy violation, trying to resample")
                n_format_fails += 1
            except BashIncorrectSyntaxError as e:
                n_format_fails += 1
                history = handle_error_with_retry(
                    exception=e,
                    template=self.templates.shell_check_error_template,
                    n_requeries=n_format_fails,
                )
            except _RetryWithOutput as e:
                history = handle_error_with_retry(
                    exception=e,
                    template=self.templates.next_step_template,
                    n_requeries=n_format_fails,
                )
            except _RetryWithoutOutput:
                pass
            except _ExitForfeit:
                return handle_error_with_autosubmission("exit_forfeit", "Exiting due to forfeit")
            except _TotalExecutionTimeExceeded:
                return handle_error_with_autosubmission(
                    "exit_total_execution_time", "Exit due to total execution time exceeded"
                )
            except CommandTimeoutError:
                return handle_error_with_autosubmission(
                    "exit_command_timeout", "Exit due to multiple consecutive command timeouts"
                )
            except RetryError as e:
                return handle_error_with_autosubmission("exit_api", f"Exit due to retry error: {e}")
            except SwerexException as e:
                return handle_error_with_autosubmission("exit_environment_error", f"Exit due to environment error: {e}")
            except RuntimeError as e:
                return handle_error_with_autosubmission("exit_error", f"Exit due to runtime error: {e}")
            except Exception as e:
                return handle_error_with_autosubmission("exit_error", f"Exit due to unknown error: {e}")

        self.logger.warning("Exit due to repeated format/blocklist/bash syntax errors")
        raise _AgentStopError(
            "RepeatedFormatError",
            [{"role": "exit", "content": "RepeatedFormatError", "extra": {"exit_status": "RepeatedFormatError", "submission": ""}}],
        )

    def add_step_to_history(self, step: StepOutput) -> None:
        """Keep raw SWE-agent history accurate, honoring error templates and observation archives."""
        self._append_history(
            {
                "role": "assistant",
                "content": step.output,
                "thought": step.thought,
                "action": step.action,
                "agent": self.name,
                "tool_calls": step.tool_calls,
                "message_type": "action",
                "thinking_blocks": step.thinking_blocks,
                "reasoning_content": step.reasoning_content,
                "reasoning_text": step.reasoning_text,
                "reasoning_items": step.reasoning_items,
                "reasoning_details": step.reasoning_details,
            },
        )
        meta = step.extra_info.get("observation_meta") or {}
        extra = meta.get("extra") or {}
        returncode = meta.get("exit_code")
        elided_chars = 0
        if step.observation.strip() == "":
            templates = [self.templates.next_step_no_output_template]
        elif len(step.observation) > self.templates.max_observation_length and not extra.get("observation_artifact"):
            templates = [self.templates.next_step_truncated_observation_template]
            elided_chars = len(step.observation) - self.templates.max_observation_length
        elif returncode not in (None, 0) and "next_step_error_template" in self.prompts:
            templates = [self.prompts["next_step_error_template"]]
        else:
            templates = [self.templates.next_step_template]
        self._add_templated_messages_to_history(
            templates,
            observation=step.observation,
            elided_chars=elided_chars,
            max_observation_length=self.templates.max_observation_length,
            returncode=returncode,
            tool_call_ids=step.tool_call_ids,
            **step.state,
        )

    def step(self) -> StepOutput:
        assert self._env is not None
        self._chook.on_step_start()
        n_step = len(self.trajectory) + 1
        self.logger.info("=" * 25 + f" STEP {n_step} " + "=" * 25)
        try:
            step_output = self.forward_with_handling(self.messages)
        except _AgentStopError as stop:
            self.chat_messages.extend(deepcopy(stop.messages))
            self.info["submission"] = stop.submission
            self.info["exit_status"] = stop.status
            self.info["model_stats"] = {"instance_cost": self.cost, "api_calls": self.n_calls}
            step_output = StepOutput(
                done=True,
                exit_status=stop.status,
                submission=stop.submission,
                observation=stop.messages[-1].get("content", "") if stop.messages else stop.status,
            )
            self._chook.on_step_done(step=step_output, info=self.info)
            return step_output

        self.add_step_to_history(step_output)
        last_record = self.model.last_response_record
        assistant_msg = deepcopy(last_record["chat_message"]) if last_record is not None else None
        if "stop_messages" in step_output.extra_info:
            if assistant_msg is not None:
                self.chat_messages.append(assistant_msg)
            self.chat_messages.extend(deepcopy(step_output.extra_info["stop_messages"]))
        elif step_output.done and step_output.exit_status == ExitStatus.SUBMITTED.value:
            if assistant_msg is not None:
                self.chat_messages.append(assistant_msg)
            submission = step_output.submission or ""
            self.chat_messages.append(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": ExitStatus.SUBMITTED.value, "submission": submission},
                }
            )
        elif step_output.done:
            if assistant_msg is not None:
                self.chat_messages.append(assistant_msg)
            self.chat_messages.append(
                {
                    "role": "exit",
                    "content": step_output.observation or str(step_output.exit_status or ""),
                    "extra": {
                        "exit_status": str(step_output.exit_status or ""),
                        "submission": step_output.submission or "",
                    },
                }
            )
        else:
            if assistant_msg is not None:
                self.chat_messages.append(assistant_msg)
            meta = step_output.extra_info.get("observation_meta") or {}
            extra_fields = dict(meta.get("extra") or {})
            raw_output = meta.get("raw_output", step_output.observation)
            exit_code = meta.get("exit_code")
            timed_out = bool(extra_fields.get("timed_out", False))
            interrupt_type = extra_fields.get("interrupt_type")
            rendered_content = self._render_observation_text(step_output.observation, meta, step_output.state)
            obs_extra = {
                **extra_fields,
                "raw_output": raw_output,
                "returncode": exit_code,
                "timed_out": timed_out,
                "interrupt_type": interrupt_type,
                "timestamp": time.time(),
            }
            if step_output.tool_call_ids:
                self.chat_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": step_output.tool_call_ids[0],
                        "content": rendered_content,
                        "extra": obs_extra,
                    }
                )
            else:
                self.chat_messages.append(
                    {
                        "role": "user",
                        "content": rendered_content,
                        "extra": obs_extra,
                    }
                )

        self.info["submission"] = step_output.submission
        self.info["exit_status"] = step_output.exit_status  # type: ignore[typeddict-item]
        self.info.update(self._get_edited_files_with_context(patch=step_output.submission or ""))  # type: ignore[typeddict-item]
        self.info["model_stats"] = {"instance_cost": self.cost, "api_calls": self.n_calls}

        self.add_step_to_trajectory(step_output)
        self._chook.on_step_done(step=step_output, info=self.info)
        return step_output

    def run(
        self,
        env: SWEEnv,
        problem_statement: ProblemStatement | ProblemStatementConfig,
        output_dir=None,
    ) -> AgentRunResult:
        if output_dir is None:
            output_dir = self._raw_traj_path.parent if self._raw_traj_path is not None else Path(".")
        return super().run(env, problem_statement, output_dir=output_dir)
