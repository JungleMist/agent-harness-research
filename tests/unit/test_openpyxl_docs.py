"""Offline documentation text conversion preserves code and excludes navigation."""
import importlib.util
from agent_research.common.paths import ROOT

spec = importlib.util.spec_from_file_location("prepare_docs", ROOT / "scripts/prepare_openpyxl_docs.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_main_content_preserves_code_indentation_and_decodes_entities():
    parser = module.MainText()
    parser.feed("<nav>ignore me</nav><div role=\"main\"><h1>Example</h1><pre>for row in rows:\n    row[0] = 1 &lt; 2\n</pre><script>ignore script</script></div><footer>ignore footer</footer>")
    text = parser.text()
    assert "for row in rows:\n    row[0] = 1 < 2\n" in text
    assert "Example" in text and "ignore" not in text


def test_nested_void_elements_do_not_leak_navigation_after_main():
    parser = module.MainText()
    parser.feed("<main><section><p>First<br>Second<img src=\"a.png\"></p></section></main><aside>excluded</aside>")
    text = parser.text()
    assert "First\nSecond" in text and "excluded" not in text
