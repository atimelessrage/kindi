"""Import layering: the per-family generation loops sit below the HTTP server.

The 2026-11-29 audit found four live cycles (`server <-> {lightning_gen, nanbeige_gen,
inkling2_gen}`) because those modules reached into `server.py` for `THINK_CLOSE`, `_looping`,
`ContextOverflow` and `_response_format_grammar`. They now come from `kindi/gen_common.py`; this
test keeps the edge from coming back, so a backend unit test never has to import FastAPI.
"""
import ast
import pathlib

KINDI = pathlib.Path(__file__).resolve().parents[1] / "kindi"


def server_imports(path):
    """Module names (top level) imported by `path`, including `from .server import ...`."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level and node.module:
                found.add(node.module.split(".")[0])
            elif node.level and not node.module:
                found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
    return found


def test_no_generation_backend_imports_the_http_server():
    offenders = sorted(p.name for p in KINDI.glob("*_gen.py") if "server" in server_imports(p))
    assert offenders == []


def test_gen_common_stays_below_the_server():
    assert "server" not in server_imports(KINDI / "gen_common.py")


def test_the_server_still_reexports_the_shared_helpers():
    """`kindi.server` keeps the names its own imports and older callers use."""
    from kindi import server

    for name in ("THINK_CLOSE", "ContextOverflow", "_looping", "_response_format_grammar",
                 "_response_format_schema"):
        assert hasattr(server, name), name
