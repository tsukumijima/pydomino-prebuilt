from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pydomino.pydomino_cpp import Aligner_cpp


class Aligner(Aligner_cpp):
    """音素遷移予測に基づく日本語音素アラインメントを実行するクラス。"""

    def __init__(
        self,
        onnxfile: str | None = None,
        *,
        num_threads: int | None = None,
    ) -> None:
        """
        コンストラクタ。ここで `onnxfile` で指定した ONNX ファイルを読み込む。

        Args:
            onnxfile (str | None): 読み込ませたい ONNX ファイルパス (None の場合は内蔵モデルを使用)
            num_threads (int | None): このインスタンスの CPU 推論で演算内に使用するスレッド数 (None または 0 の場合は ONNX Runtime の既定値を使用)

        Raises:
            TypeError: `num_threads` に整数以外を指定した場合
            ValueError: `num_threads` に負の値を指定した場合
        """

        # Python の bool と NumPy 2.2 以前の np.bool_ は整数として変換されうるため、セッション初期化前に除外する
        if isinstance(num_threads, (bool, np.bool_)):
            raise TypeError("num_threads must be an integer or None.")

        if onnxfile is None:
            # デフォルトの内蔵モデルを使用
            default_model_path = (
                Path(__file__).parent / "onnx_model" / "phoneme_transition_model.onnx"
            )
            if not default_model_path.exists():
                raise FileNotFoundError(
                    f"Default model not found at {default_model_path}. "
                    "Please specify onnxfile parameter explicitly."
                )
            onnxfile = str(default_model_path)

        super().__init__(onnxfile, 0 if num_threads is None else num_threads)

    def align(
        self,
        waveform_mono_16kHz: NDArray[np.float32],
        phonemes: str,
        min_aligned_timeframe: int,
    ) -> list[tuple[float, float, str]]:
        """
        音素遷移予測に基づく日本語音素アラインメントを実行する関数。

        Args:
            waveform_mono_16kHz (NDArray[np.float32]): 16kHz のモノラル音声信号 ((-1, 1) に正規化された 32bit 浮動小数点配列)
            phonemes (str): 半角スペース区切りの音素列
            min_aligned_timeframe (int): 両端にある `pau` 音素以外のすべての音素に割り当てられる最低時間フレーム (1フレーム10ミリ秒なので、min_aligned_timeframe=3 ですべての音素に30ミリ秒以上が割り当てられる)

        Returns:
            list[tuple[float, float, str]]: アラインメント結果 (`(開始秒数, 終了秒数, 音素)` のタプル列)
        """

        return super().align(waveform_mono_16kHz, phonemes, min_aligned_timeframe)

    def release(self) -> None:
        """ONNX Runtime のセッションを解放する。インスタンスを破棄したときも自動的に解放する。"""

        super().release()
