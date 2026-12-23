from collections.abc import Callable
from typing import overload

import numpy as np
from numpy.typing import NDArray

class Aligner_cpp:
    """音素遷移予測モデルの C++ 実装バインディング。"""

    @overload
    def __init__(
        self,
        onnxfile: str,
        num_threads: int = 0,
        enable_cpu_mem_arena: bool = True,
    ) -> None:
        """
        指定した ONNX モデルを読み込んでセッションを初期化する。

        Args:
            onnxfile (str): 読み込む ONNX モデルファイルのパス
            num_threads (int): CPU 推論時に使うスレッド数 (`intra_op_num_threads`)。
                0 の場合は ONNX Runtime の既定に従う
            enable_cpu_mem_arena (bool): CPU 推論時にメモリアリーナを使うか (デフォルト: True)。
                多数の入力を処理したときのメモリ使用量の漸増を抑えたい場合は False を指定する
        """
        ...

    @overload
    def __init__(
        self,
        *,
        _inference: Callable[
            [NDArray[np.float32]], tuple[NDArray[np.float32], NDArray[np.float32]]
        ],
    ) -> None:
        """
        Python の関数を推論エンジンとして使用する。

        Args:
            _inference (Callable[[NDArray[np.float32]], tuple[NDArray[np.float32], NDArray[np.float32]]]): 推論エンジンの関数
        """
        ...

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
            waveform_mono_16kHz (NDArray[np.float32]): 16kHz のモノラル音声信号 ((-1, 1) に正規化された 32bit 浮動小数点配列)
            phonemes (str): 半角スペース区切りの音素列
            min_aligned_timeframe (int): 両端にある `pau` 音素以外のすべての音素に割り当てられる最低時間フレーム
                (1フレーム10ミリ秒なので、min_aligned_timeframe=3 ですべての音素に30ミリ秒以上が割り当てられる)

        Returns:
            list[tuple[float, float, str]]: アラインメント結果 (`(開始秒数, 終了秒数, 音素)` のタプル列)
        """
        ...

    def release(self) -> None:
        """
        ONNX Runtime のセッションとスレッドプールを解放する。
        """
        ...
