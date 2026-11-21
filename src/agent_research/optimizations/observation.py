"""Recoverable, outbound-only observation previews; no harness dependencies."""
from __future__ import annotations
import base64
import hashlib
import shlex
import uuid
from pydantic import BaseModel, ConfigDict, Field

class ObservationTruncationConfig(BaseModel):
    enabled: bool = False
    max_tokens: int = Field(default=4096, ge=512)
    head_ratio: float = Field(default=0.6, gt=0, lt=1)
    preserve_error_context: bool = True
    model_config = ConfigDict(extra="forbid")

def archive_output(environment, result, cwd=""):
    """Write captured output without rerunning the action. Publish only after success."""
    text = result.get("output", "")
    if not text:
        return result
    path = "/tmp/agent-observation-" + uuid.uuid4().hex + ".txt"
    data = text.encode("utf-8")
    try:
        # Bounded commands avoid exec argument limits for very large observations.
        for offset in range(0, len(data), 24000):
            payload = base64.b64encode(data[offset:offset+24000]).decode()
            mode = "xb" if offset == 0 else "ab"
            code = f"import base64; f=open({path!r},{mode!r}); f.write(base64.b64decode({payload!r})); f.close()"
            out = environment.execute({"command": shlex.join(["python3", "-c", code])}, cwd=cwd)
            if out.get("returncode") != 0:
                raise OSError("output archive write failed")
    except Exception as error:
        return dict(result, extra={**result.get("extra", {}), "observation_archive_error": type(error).__name__})
    return dict(result, extra={**result.get("extra", {}), "observation_artifact": path,
        "observation_sha256": hashlib.sha256(data).hexdigest()})

class ObservationTruncator:
    def __init__(self, options, count):
        self.options = options
        self.count = lambda text: count([{"role": "user", "content": text}])
        self.events = []
        self.seen = set()
        # Previews are deterministic per message; prepare() re-applies them every query.
        self.previews = {}

    def apply(self, history):
        if not self.options.enabled:
            return history
        for message in history:
            if message.get("role") != "tool":
                continue
            content = message.get("content")
            extra = message.get("extra", {})
            # LastN has already removed these outputs; never restore them.
            if not isinstance(content, str) or content.startswith("Old environment output:"):
                continue
            raw = extra.get("raw_output", content)
            if not isinstance(raw, str):
                continue
            cache_key = (message.get("tool_call_id"), hashlib.sha256(content.encode()).hexdigest())
            if cache_key not in self.previews:
                self.previews[cache_key] = self._preview(content, raw, extra)
            result = self.previews[cache_key]
            if result is None:
                continue
            preview, event = result
            message["content"] = preview
            key = (message.get("tool_call_id"), extra.get("observation_sha256"))
            self.events.append({"tool_call_id": key[0], **event, "first_display": key not in self.seen})
            self.seen.add(key)
        return history

    def _preview(self, content, raw, extra):
        """Return (preview, event fields), or None to keep the content unchanged."""
        before = self.count(content)
        if before <= self.options.max_tokens:
            return None
        path = extra.get("observation_artifact")
        if not path:
            # No recoverable copy: retain content and let normal context limits apply.
            return None
        lines = raw.splitlines(keepends=True)
        prefix = (f"[Truncated preview; full UTF-8 output: {path}; returncode={extra.get('returncode')}. "
                  "Omitted data has NOT been inspected. Read lines with sed -n 'START,ENDp' FILE. "
                  "For wide lines use python3 to read FILE and slice characters. Do not rerun mutating commands.]\n")
        selected = set()
        candidates = []
        if self.options.preserve_error_context:
            # Preserve traceback context even when a handled exception exits zero.
            for i, line in enumerate(lines):
                if line.startswith("Traceback (most recent call last):"):
                    candidates.extend(range(i, min(i+16, len(lines))))
            if extra.get("returncode") not in (None, 0) or extra.get("exception_info"):
                candidates.extend(range(max(0,len(lines)-12),len(lines)))
        n = len(lines)
        # Interleave head and tail candidates at the declared ratio.
        h, t = 0, n-1
        for step in range(n):
            if h > t: break
            if (step+1)*self.options.head_ratio >= h+1:
                candidates.append(h); h += 1
            else:
                candidates.append(t); t -= 1
        def render(indices):
            parts = [prefix]; previous = -1
            for i in sorted(indices):
                if i > previous+1:
                    parts.append(f"[Output lines {previous+2}-{i} omitted]\n")
                parts.append(f"L{i+1}: " + lines[i].rstrip("\n") + "\n")
                previous = i
            if previous < n-1:
                parts.append(f"[Output lines {previous+2}-{n} omitted]\n")
            return "".join(parts)
        def fits(indices):
            return self.count(render(indices)) <= self.options.max_tokens
        # Head/tail priority stays deterministic. Until two lines fit, oversized candidates
        # are skipped one by one; afterwards keep the longest fitting candidate prefix.
        # Binary search needs O(log n) renders instead of one render per line.
        ordered = list(dict.fromkeys(candidates))
        position = 0
        while position < len(ordered) and len(selected) < 2:
            trial = selected | {ordered[position]}
            position += 1
            if fits(trial):
                selected = trial
        if len(selected) >= 2:
            low, high = 0, len(ordered) - position
            while low < high:
                middle = (low + high + 1) // 2
                if fits(selected | set(ordered[position:position + middle])):
                    low = middle
                else:
                    high = middle - 1
            selected |= set(ordered[position:position + low])
        preview = render(selected)
        if not selected and lines:
            # Oversized row/formula: explicitly incomplete, exact character offsets.
            base = prefix + "[INCOMPLETE text/formula; original character prefix 0:"
            size = min(len(raw), self.options.max_tokens*4)
            while size and self.count(base+str(size)+"]\n"+raw[:size]+"\n[remaining characters omitted]") > self.options.max_tokens:
                size //= 2
            preview = base+str(size)+"]\n"+raw[:size]+"\n[remaining characters omitted]"
        display_tokens = self.count(preview)
        if display_tokens > self.options.max_tokens:
            return None
        return preview, {"artifact": path, "original_tokens": before, "display_tokens": display_tokens,
            "retained_output_lines": [i+1 for i in sorted(selected)], "output_lines": n}
