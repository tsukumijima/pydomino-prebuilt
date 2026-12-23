from collections.abc import Callable
from typing import overload

import numpy as np
from numpy.typing import NDArray

class Aligner_cpp:
    """音素遷移予測モデルの C++ 実装バインディング。"""

    @overload
    def __init__(
        self, onnxfile: str, num_threads: int = 0, enable_cpu_mem_arena: bool = True
    ) -> None:
        """
        指定した ONNX モデルを読み込んでセッションを初期化する。

        Args:
            onnxfile (str): 読み込む ONNX モデルファイルのパス
            num_threads (int): このセッションの CPU 推論で演算内に使用するスレッド数 (0 の場合は ONNX Runtime の既定値を使用)
            enable_cpu_mem_arena (bool): CPU のメモリアリーナを使うか
        """
        ...

    @overload
    def __init__(
        self,
        *,
        _inference: Callable[
            [NDArray[np.float32]], tuple[NDArray[np.float32], NDArray[np.float32]]
        ],
    ) -> None: ...
    def align(
        self,
        waveform_mono_16kHz: NDArray[np.float32],
        phonemes: str,
        min_aligned_timeframe: int,
        /,
    ) -> list[tuple[float, float, str]]:
        """
        音素遷移予測に基づく日本語音素アラインメントを実行する。

        Args:
            waveform_mono_16kHz (NDArray[np.float32]): 16kHz モノラル音声信号 ((-1, 1) に正規化された 32bit 浮動小数点配列)
            phonemes (str): 半角スペース区切りの音素列
            min_aligned_timeframe (int): 両端の `pau` 以外の各音素に割り当てる最小時間フレーム数 (1フレームは10ミリ秒)

        Returns:
            list[tuple[float, float, str]]: `(開始秒数, 終了秒数, 音素)` のタプル列
        """
        ...

    def release(self) -> None:
        """ONNX Runtime のセッションとスレッドプールを解放する。"""
        ...
