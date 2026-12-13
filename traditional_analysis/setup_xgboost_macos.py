#!/usr/bin/env python3
"""Optional Intel Mac fix inside this project's venv, without a Homebrew build.
XGBoost 2.1.4 can share the OpenMP library bundled with scikit-learn.
The original XGBoost library is backed up before changing its dependency path.
"""
import importlib.metadata
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def main():
    if platform.system() != 'Darwin' or platform.machine() != 'x86_64':
        print('This helper is only needed on Intel macOS.')
        return
    check = subprocess.run([sys.executable, '-c', 'import xgboost'], capture_output=True)
    if check.returncode == 0:
        print('XGBoost imports successfully; no changes needed.')
        return
    if sys.prefix == sys.base_prefix:
        raise SystemExit('Run this helper using the project .venv Python.')
    version = importlib.metadata.version('xgboost')
    if version != '2.1.4':
        raise SystemExit('Install the pinned xgboost==2.1.4 from requirements.txt first.')
    distribution = importlib.metadata.distribution('xgboost')
    lib = Path(distribution.locate_file('xgboost/lib/libxgboost.dylib')).resolve()
    omp = lib.parent.parent.parent / 'sklearn' / '.dylibs' / 'libomp.dylib'
    if not lib.is_relative_to(Path(sys.prefix).resolve()) or not omp.exists():
        raise SystemExit('Expected project-local XGBoost and scikit-learn OpenMP library not found.')
    backup = lib.with_name('libxgboost.dylib.original')
    if not backup.exists():
        shutil.copy2(lib, backup)
    subprocess.run(['install_name_tool', '-change', '@rpath/libomp.dylib',
                    '@loader_path/../../sklearn/.dylibs/libomp.dylib', str(lib)], check=True)
    subprocess.run([sys.executable, '-c', 'import xgboost; print("XGBoost", xgboost.__version__)'], check=True)
    print('Configured a shared project-local OpenMP runtime. No system libraries changed.')


if __name__ == '__main__':
    main()
