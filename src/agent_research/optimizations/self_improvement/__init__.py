"""RSI as an agent_research optimization: the iteration axis and the evolution action.

The strategy axis (L1/L2 methods, validation, structured state) lives in the standalone
``rsi`` package. This package adapts Harbor batches into ``rsi.TrajectoryRecord`` inputs,
injects the LLM transport and the Harbor coach runner, schedules offline/online rounds, and
applies ``rsi.AgentState`` to subject runs (``apply.apply_state``).
"""
