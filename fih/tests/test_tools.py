from pathlib import Path
import pytest


def test_calculator_rejects_code_and_bounds_exponents():
    from fih.tools import calculate

    assert calculate("(12.5 * 8) + 2**5")["value"] == 132
    for expression in ["__import__('os').getcwd()", "9**999999", "[0]*1000000000"]:
        with pytest.raises(ValueError):
            calculate(expression)


def test_sandbox_runs_tests_without_home_or_network():
    from fih.tools import run_python

    result = run_python(
        "def add(a,b): return a+b",
        "assert add(2,3)==5\nimport os,socket\nassert not os.path.exists("
        + repr(str(Path.home()))
        + ')\ns=socket.socket()\ns.settimeout(.2)\ntry:\n s.connect(("1.1.1.1",80))\n raise AssertionError("network escaped")\nexcept OSError: pass\nprint("checks passed")',
    )
    assert result["exit_code"] == 0, result
    assert "checks passed" in result["stdout"]


def test_sandbox_timeout():
    from fih.tools import run_python

    result = run_python("while True: pass", "", timeout=1)
    assert result["timed_out"]


def test_sandbox_cannot_redirect_captured_output_to_host_file(tmp_path):
    from fih.tools import run_python

    secret = tmp_path / "outside-sentinel.txt"
    secret.write_text("OUTSIDE_SANDBOX_SENTINEL")
    code = (
        'import os\nfor name in ("stdout", "stderr"):\n p="/work/"+name\n if os.path.lexists(p): os.unlink(p)\n os.symlink('
        + repr(str(secret))
        + ',p)\nprint("safe output")'
    )
    result = run_python(code)
    assert "OUTSIDE_SANDBOX_SENTINEL" not in result["stdout"] + result["stderr"]
    assert "safe output" in result["stdout"]


def test_sandbox_bounds_total_writable_space_and_exports_small_artifacts():
    from fih.tools import run_python

    result = run_python("""import os, errno
with open('result.txt','w') as f: f.write('artifact content')
try:
 for i in range(12):
  with open('/work/fill-'+str(i),'wb') as f: f.write(b'x'*1024*1024)
except OSError as e:
 assert e.errno == errno.ENOSPC
 print('storage bounded')
else: raise AssertionError('aggregate writable space was unbounded')
""")
    assert result["exit_code"] == 0, result
    assert "storage bounded" in result["stdout"]
    assert {"name": "result.txt", "text": "artifact content"} in result["artifacts"]
