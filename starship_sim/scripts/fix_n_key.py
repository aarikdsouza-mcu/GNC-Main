import ast
import re
import select
import shutil
import sys
from pathlib import Path

sim_path = Path("gnc_catch_sim.py")
code = sim_path.read_text()

backup_dir = Path("archive/backups")
backup_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(sim_path, backup_dir / "gnc_catch_sim.py.bak_nkey")

# 1. Inspect current wiring before patching
has_flag = "_NEXT_EPISODE_REQUESTED" in code
has_cb_def = "def _on_viewer_key(" in code
has_cb_wired = bool(re.search(r"launch_passive\([^)]*key_callback\s*=\s*_on_viewer_key", code))
ep_default = re.search(r"--episodes[\"'][^)]*default\s*=\s*(\d+)", code)
print(
    f"[DIAG] flag={has_flag} | _on_viewer_key={has_cb_def} | "
    f"launch_passive_wired={has_cb_wired} | default_episodes={ep_default.group(1) if ep_default else 'unknown'}"
)

# 2. Ensure module-level flags and non-blocking stdin fallback helper exist
helper_block = '''_NEXT_EPISODE_REQUESTED = False
_MANUAL_ABORT_REQUESTED = False


def _check_next_episode_requested() -> bool:
    global _NEXT_EPISODE_REQUESTED
    if _NEXT_EPISODE_REQUESTED:
        return True
    try:
        if sys.stdin and sys.stdin.isatty():
            r, _, _ = select.select([sys.stdin], [], [], 0.0)
            if r:
                line = sys.stdin.readline().strip().lower()
                if line in ("n", "next", ""):
                    _NEXT_EPISODE_REQUESTED = True
                    print("  >>> ['N' ENTERED IN TERMINAL] Advancing to next episode...")
                    return True
    except Exception:
        pass
    return False
'''

if "import select" not in code:
    code = "import select\n" + code
if "import sys" not in code:
    code = "import sys\n" + code

# Remove old standalone flag lines if present so helper_block owns them cleanly
code = re.sub(r"^[ \t]*_NEXT_EPISODE_REQUESTED\s*=\s*False\s*\n", "", code, flags=re.M)
code = re.sub(r"^[ \t]*_MANUAL_ABORT_REQUESTED\s*=\s*False\s*\n", "", code, flags=re.M)

# 3. Replace or insert _on_viewer_key with immediate print feedback and N/n/Enter handling
clean_key_fn = helper_block + '''

def _on_viewer_key(keycode):
    global _NEXT_EPISODE_REQUESTED, _MANUAL_ABORT_REQUESTED
    if keycode in (ord("N"), ord("n"), 78, 110, 257, 335):
        if not _NEXT_EPISODE_REQUESTED:
            print("  >>> ['N' PRESSED] Advancing to next episode...")
        _NEXT_EPISODE_REQUESTED = True
    elif keycode in (ord("A"), ord("a"), 65, 97):
        if not _MANUAL_ABORT_REQUESTED:
            print("  >>> [MANUAL ABORT KEY PRESSED] Commanding tower wave-off -> contingency pad!")
        _MANUAL_ABORT_REQUESTED = True


'''

if "def _on_viewer_key(" in code:
    code, n_key = re.subn(
        r"(?s)(?:def _check_next_episode_requested\(\).*?)?def _on_viewer_key\(keycode\):.*?(?=\ndef [a-zA-Z_])",
        clean_key_fn.rstrip(),
        code,
        count=1,
    )
    assert n_key == 1, "Failed to update _on_viewer_key"
else:
    assert "def main(" in code, "Could not locate def main( in gnc_catch_sim.py"
    code = code.replace("def main(", clean_key_fn + "def main(", 1)

# 4. Ensure launch_passive passes key_callback=_on_viewer_key
def _wire_launch_passive(m: re.Match) -> str:
    call = m.group(0)
    if "key_callback" in call:
        return re.sub(r"key_callback\s*=\s*[^,)]+", "key_callback=_on_viewer_key", call)
    return call[:-1] + ", key_callback=_on_viewer_key)"

code, n_lp = re.subn(r"mujoco\.viewer\.launch_passive\([^)]*\)", _wire_launch_passive, code)
print(f"[OK] Wired key_callback=_on_viewer_key across {n_lp} launch_passive() call(s).")

# 5. Route _NEXT_EPISODE_REQUESTED checks in while-loops through _check_next_episode_requested()
code, n_while = re.subn(
    r"while\s+([^:\n]*?)\bnot\s+_NEXT_EPISODE_REQUESTED\b",
    r"while \1not _check_next_episode_requested()",
    code,
)
code, n_if = re.subn(
    r"if\s+_NEXT_EPISODE_REQUESTED\s*:",
    r"if _check_next_episode_requested():",
    code,
)
print(f"[OK] Updated {n_while} wait-loop(s) and {n_if} branch check(s) to poll viewer + terminal keys.")

ast.parse(code)
sim_path.write_text(code)
print("[OK] Saved AST-verified gnc_catch_sim.py.")
