import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    """同梱の domino 実行バイナリへ引数を引き渡して起動する。"""

    package_dir = Path(__file__).resolve().parent
    binary_name = "domino.exe" if os.name == "nt" else "domino"
    binary_path = package_dir / binary_name

    if not binary_path.exists():
        print(f"Error: {binary_path} not found")
        sys.exit(1)

    # --onnx_path が指定されていない場合は内蔵モデルのパスを補う (--onnx_path=パス 形式にも対応する)
    args = sys.argv[1:]
    has_onnx_path_arg = False
    for arg in args:
        if arg == "--onnx_path" or arg.startswith("--onnx_path="):
            has_onnx_path_arg = True
            break
    if has_onnx_path_arg is False:
        default_model_path = package_dir / "onnx_model" / "phoneme_transition_model.onnx"
        if default_model_path.exists():
            args.extend(["--onnx_path", str(default_model_path)])
        else:
            print(f"Error: Default model not found at {default_model_path}")
            print("Please specify --onnx_path explicitly")
            sys.exit(1)

    # Windows の os.execvp() (_wexecvp()) は空白を含む引数を引用符なしで分割するため、subprocess.run() 経由で終了コードを伝播させる
    if os.name == "nt":
        completed = subprocess.run([str(binary_path), *args], check=False)
        sys.exit(completed.returncode)

    os.execvp(str(binary_path), [str(binary_path), *args])


if __name__ == "__main__":
    main()
