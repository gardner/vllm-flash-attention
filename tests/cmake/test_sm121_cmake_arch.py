import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_cmake_script(script: str, tmp_path: Path) -> str:
    script_path = tmp_path / "check_sm121_arch.cmake"
    output_path = tmp_path / "result.txt"
    script_path.write_text(script)
    subprocess.run(
        ["cmake", "-P", str(script_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return output_path.read_text().strip()


def _run_cmake_configure(script: str, tmp_path: Path) -> str:
    source_path = tmp_path / "project"
    build_path = tmp_path / "build"
    output_path = tmp_path / "result.txt"
    source_path.mkdir()
    (source_path / "CMakeLists.txt").write_text(script)
    subprocess.run(
        ["cmake", "-S", str(source_path), "-B", str(build_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return output_path.read_text().strip()


def test_cuda13_supported_archs_include_native_sm121a():
    cmake_lists = (REPO_ROOT / "CMakeLists.txt").read_text()
    match = re.search(
        r"CMAKE_CUDA_COMPILER_VERSION\}\s+VERSION_GREATER_EQUAL\s+13\.0\)\s+"
        r"(?:#[^\n]*\n\s*)*"
        r'list\(APPEND CUDA_SUPPORTED_ARCHS "([^"]+)" "([^"]+)" "([^"]+)" "([^"]+)"\)',
        cmake_lists,
        re.MULTILINE,
    )

    assert match is not None
    assert "12.1a" in match.groups()


def test_fa2_arch_selection_prefers_native_sm121a(tmp_path):
    cmake_lists = (REPO_ROOT / "CMakeLists.txt").read_text()
    assert 'cuda_archs_loose_intersection(FA2_ARCHS "8.0+PTX;12.1a"' in cmake_lists

    script = f"""
cmake_minimum_required(VERSION 3.26)
include("{REPO_ROOT / "cmake" / "utils.cmake"}")
cuda_archs_loose_intersection(FA2_ARCHS "8.0+PTX;12.1a" "12.1a")
file(WRITE "{tmp_path / "result.txt"}" "${{FA2_ARCHS}}")
"""
    assert _run_cmake_script(script, tmp_path) == "12.1a"


def test_sm121a_gencode_uses_arch_specific_compute_target(tmp_path):
    kernel = tmp_path / "project" / "kernel.cu"
    script = f"""
cmake_minimum_required(VERSION 3.26)
project(check_sm121_gencode NONE)
include("{REPO_ROOT / "cmake" / "utils.cmake"}")
file(WRITE "{kernel}" "__global__ void kernel() {{}}")
set_gencode_flags_for_srcs(SRCS "{kernel}" CUDA_ARCHS "12.1a")
get_source_file_property(OPTS "{kernel}" COMPILE_OPTIONS)
file(WRITE "{tmp_path / "result.txt"}" "${{OPTS}}")
"""
    assert _run_cmake_configure(script, tmp_path) == (
        "$<$<COMPILE_LANGUAGE:CUDA>:-gencode;arch=compute_121a,code=sm_121a>"
    )
