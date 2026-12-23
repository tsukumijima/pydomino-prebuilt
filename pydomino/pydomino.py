import operator
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pydomino.pydomino_cpp import Aligner_cpp


ONNXProvider = str | tuple[str, dict[str, Any]]


class Aligner(Aligner_cpp):
    """音素遷移予測に基づく日本語音素アラインメントを実行するクラス。"""

    def __init__(
        self,
        onnxfile: str | None = None,
        *,
        onnx_providers: Sequence[ONNXProvider] | None = None,
        allow_provider_fallback: bool = True,
        cpu_num_threads: int | None = None,
        enable_cpu_mem_arena: bool | None = None,
        onnx_session_options: Any | None = None,
        num_threads: int | None = None,
    ) -> None:
        """
        コンストラクタ。ここで `onnxfile` で指定した ONNX ファイルを読み込む。

        Args:
            onnxfile (str | None): 読み込む ONNX モデルファイルのパス (省略時は同梱のモデルを利用する)
            onnx_providers (Sequence[ONNXProvider] | None): ONNX Runtime の Execution Provider 名、または `(名前, 設定辞書)` のタプルを優先順に並べたシーケンス。
                `onnx_session_options` と両方省略した場合は同梱の CPU 版 ONNX Runtime を利用する。
                `onnx_session_options` のみ指定して本引数を省略した場合は、`CUDAExecutionProvider` が利用可能なら優先し、続けて `CPUExecutionProvider` を選択する
            allow_provider_fallback (bool): 最優先の Execution Provider で初期化や推論に失敗した際、後続プロバイダへのフォールバックを許可するか (デフォルト: True) 。
                `CUDAExecutionProvider` に厳密に固定したい場合は False を指定する
            cpu_num_threads (int | None): CPU 推論時に使うスレッド数 (`intra_op_num_threads`) 。
                1台のマシンで複数のプロセスを動かすときなどに CPU 使用量を抑えたい場合に1以上の整数を指定する。
                省略時は ONNX Runtime の既定に従う (`onnx_session_options` を渡した場合はその設定を維持する)
            enable_cpu_mem_arena (bool | None): CPU 推論時にメモリアリーナを使うか。
                多数の入力を処理したときのメモリ使用量の漸増を抑えたい場合は False を指定する。
                省略時は ONNX Runtime の既定に従う (`onnx_session_options` を渡した場合はその設定を維持する)
            onnx_session_options (Any | None): セッションの作成に使う `onnxruntime.SessionOptions` オブジェクト。
                省略時は既定の `SessionOptions` を利用する。
                `cpu_num_threads` や `enable_cpu_mem_arena` を併用した場合は、渡したオブジェクトの対応する属性が指定値で上書きされる
            num_threads (int | None): 非推奨。代わりに `cpu_num_threads` を使うこと

        Notes:
            onnx_providers または onnx_session_options を指定するには、別途 onnxruntime や onnxruntime-gpu などの
            パッケージが別途インストールされている必要がある。両方とも省略した際は、同梱の CPU 版 ONNX Runtime が利用される。

        Raises:
            TypeError: `num_threads` に整数以外を指定した場合
            ValueError: スレッド数が不正な場合、または実行プロバイダの列が空の場合
            RuntimeError: 指定したプロバイダが利用できない場合、または許可していないフォールバックが発生した場合
        """

        # 従来の num_threads だけは 0 でも ONNX Runtime の既定値を使う
        if cpu_num_threads is not None:
            if isinstance(cpu_num_threads, (bool, np.bool_)):
                raise TypeError("cpu_num_threads must be an integer or None.")
            cpu_num_threads = operator.index(cpu_num_threads)
        elif num_threads is not None:
            if isinstance(num_threads, (bool, np.bool_)):
                raise TypeError("num_threads must be an integer or None.")
            cpu_num_threads = operator.index(num_threads) or None
        if cpu_num_threads is not None and cpu_num_threads < 1:
            raise ValueError(f"cpu_num_threads must be 1 or greater: {cpu_num_threads}")

        if onnxfile is None:
            # 同梱のモデルを使う
            default_model_path = (
                Path(__file__).parent / "onnx_model" / "phoneme_transition_model.onnx"
            )
            if not default_model_path.exists():
                raise FileNotFoundError(
                    f"Default model not found at {default_model_path}. "
                    "Please specify onnxfile parameter explicitly."
                )
            onnxfile = str(default_model_path)

        # onnx_providers と onnx_session_options の両方が指定されていない場合は、同梱の CPU 版 ONNX Runtime を利用する
        if onnx_providers is None and onnx_session_options is None:
            # CPU のスレッド数とメモリアリーナは、同梱の ONNX Runtime でも設定可能なので値を渡す
            super().__init__(onnxfile, cpu_num_threads or 0, enable_cpu_mem_arena is not False)
            return

        if onnx_providers is not None and not onnx_providers:
            raise ValueError("onnx_providers must not be empty.")

        # onnxruntime (同梱のネイティブライブラリではなく Python パッケージの方) は任意依存のため、必要なときだけ遅延インポートする
        # onnx_providers または onnx_session_options が指定されているのに onnxruntime がインストールされていない環境では、ここで ImportError が発生する
        import onnxruntime

        # 利用可能な Execution Provider を取得し、指定がない場合は CUDAExecutionProvider を優先する
        available_providers = onnxruntime.get_available_providers()
        if onnx_providers is None:
            providers: list[ONNXProvider] = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in available_providers
                else ["CPUExecutionProvider"]
            )
        else:
            providers = list(onnx_providers)

        # ONNX Runtime は未登録のプロバイダを警告だけで無視するため、指定ミスをここで通知する
        provider_names = [item if isinstance(item, str) else item[0] for item in providers]
        missing_providers = [name for name in provider_names if name not in available_providers]
        if missing_providers:
            raise RuntimeError(f"Unavailable ONNX Runtime providers: {missing_providers}")

        # 渡された SessionOptions では、明示した項目だけを変更する
        session_options = onnx_session_options or onnxruntime.SessionOptions()
        if cpu_num_threads is not None:
            session_options.intra_op_num_threads = cpu_num_threads
        if enable_cpu_mem_arena is not None:
            session_options.enable_cpu_mem_arena = enable_cpu_mem_arena
        session = onnxruntime.InferenceSession(
            onnxfile, sess_options=session_options, providers=providers
        )
        if not allow_provider_fallback:
            # CUDA の初期化失敗で既に CPU に切り替わった場合を検出し、推論時の再試行も止める
            if session.get_providers()[0] != provider_names[0]:
                raise RuntimeError(
                    f"ONNX Runtime did not activate the requested provider: {provider_names[0]}"
                )
            session.disable_fallback()

        def infer(waveform: NDArray[np.float32]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
            """
            1件の音声から、音素遷移と空白の対数確率を求める。

            Args:
                waveform (NDArray[np.float32]): 16kHz のモノラル音声信号

            Returns:
                tuple[NDArray[np.float32], NDArray[np.float32]]: 時刻ごとの音素遷移と空白の対数確率
            """

            transitions, blanks = session.run(
                ["transition_logprobs", "blank_logprobs"], {"input_waveform": waveform[None, :]}
            )
            return (
                cast(NDArray[np.float32], transitions).squeeze(axis=0),
                cast(NDArray[np.float32], blanks).squeeze(axis=0),
            )

        super().__init__(_inference=infer)

    def align(
        self,
        waveform_mono_16kHz: NDArray[np.float32],
        phonemes: str,
        min_aligned_timeframe: int,
    ) -> list[tuple[float, float, str]]:
        """
        音素遷移予測に基づく日本語音素アラインメントを実行する。

        Args:
            waveform_mono_16kHz (NDArray[np.float32]): 16kHz のモノラル音声信号 ((-1, 1) に正規化された 32bit 浮動小数点配列)
            phonemes (str): 半角スペース区切りの音素列
            min_aligned_timeframe (int): 両端にある `pau` 音素以外のすべての音素に割り当てられる最低時間フレーム
                (1フレーム10ミリ秒なので、min_aligned_timeframe=3 ですべての音素に30ミリ秒以上が割り当てられる)

        Returns:
            list[tuple[float, float, str]]: アラインメント結果 (`(開始秒数, 終了秒数, 音素)` のタプル列)
        """

        return super().align(waveform_mono_16kHz, phonemes, min_aligned_timeframe)

    def release(self) -> None:
        """
        ONNX Runtime のセッションとスレッドプールを解放する。インスタンスを破棄したときも自動的に解放される。
        """

        super().release()
