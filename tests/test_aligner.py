"""
pydomino.Aligner および domino CLI の公開インターフェイスと回帰条件を検証するテストスイート。
"""

import gc
import importlib
import itertools
import os
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import wave
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

import pydomino


EXAMPLE_WAV_PATH = Path(__file__).resolve().parents[1] / "example" / "dowaNgo.wav"
PHONEMES = "d o w a N g o"
EXPECTED_PHONEMES = ["pau", "d", "o", "w", "a", "N", "g", "o", "pau"]

# PyPI 公開版 1.2.1-post2 の Aligner で example/dowaNgo.wav をアラインメントした際の各音素の終了フレーム (末尾の pau を除く、1フレームは10ミリ秒)
EXPECTED_END_TIMEFRAMES: dict[int, list[int]] = {
    1: [11, 12, 17, 21, 36, 47, 49, 62],
    3: [0, 12, 17, 21, 36, 46, 49, 62],
    5: [0, 12, 17, 22, 36, 47, 52, 62],
}

# 最小フレーム数が 0 まで縮小される 240 サンプル (2フレーム) の区間における、両端の pau を除く音素遷移の最適フレーム
SHORT_AUDIO_END_TIMEFRAMES: dict[tuple[int, str], list[int]] = {
    (7600, "u e"): [0, 0, 1],
    (2000, "u e"): [0, 1, 1],
    (7200, "d o w a N g o"): [0, 0, 0, 1, 1, 1, 1, 1],
}

# Linux 環境で自プロセスのスレッド一覧を参照する /proc ディレクトリ
THREAD_DIRECTORY = Path("/proc/self/task")

# 既定のスレッドプールを持つ Aligner を作成してから fork() し、子プロセス側での破棄と終了を検証するスクリプト
FORK_SCRIPT = textwrap.dedent(
    """
    import gc
    import os
    import sys
    import time

    import numpy as np

    import pydomino

    mode = sys.argv[1]
    aligner = pydomino.Aligner()
    pid = os.fork()
    if pid == 0:
        if mode == "release":
            aligner.release()
            try:
                aligner.align(np.zeros(1600, dtype=np.float32), "a", 3)
            except RuntimeError:
                pass
            else:
                sys.exit(1)
        elif mode == "del":
            del aligner
            gc.collect()
        sys.exit(0)

    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        waited_pid, status = os.waitpid(pid, os.WNOHANG)
        if waited_pid == pid:
            print(f"child exit code: {os.waitstatus_to_exitcode(status)}")
            break
        time.sleep(0.01)
    else:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        print("child timed out")
    aligner.release()
    """
)


def load_example_waveform() -> NDArray[np.float32]:
    """
    example/dowaNgo.wav を (-1, 1) に正規化した float32 配列として読み込む。

    Returns:
        NDArray[np.float32]: 16kHz のモノラル音声信号
    """

    with wave.open(str(EXAMPLE_WAV_PATH)) as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == 16000
        samples = np.frombuffer(
            wav_file.readframes(wav_file.getnframes()),
            dtype=np.int16,
        )
    return (samples.astype(np.float32) / np.float32(32768.0)).astype(np.float32)


def build_expected_alignment(
    min_aligned_timeframe: int,
    num_samples: int,
) -> list[tuple[float, float, str]]:
    """
    公開版 1.2.1-post2 の Aligner が返すアラインメント結果の期待値を組み立てる。

    Args:
        min_aligned_timeframe (int): アラインメントに指定した最小フレーム数
        num_samples (int): 音声のサンプル数

    Returns:
        list[tuple[float, float, str]]: `(開始秒数, 終了秒数, 音素)` のタプル列
    """

    # C++ 側と同様にフレーム番号と秒数を float32 精度で計算する
    end_seconds = [
        float(np.float32(frame) / np.float32(100))
        for frame in EXPECTED_END_TIMEFRAMES[min_aligned_timeframe]
    ]
    end_seconds.append(float(np.float32(num_samples) / np.float32(16000)))
    begin_seconds = [0.0, *end_seconds[:-1]]
    return list(zip(begin_seconds, end_seconds, EXPECTED_PHONEMES))


def count_process_threads() -> int:
    """
    現在のプロセスに属する OS スレッド数を返す。

    Returns:
        int: スレッド数
    """

    return len(os.listdir(THREAD_DIRECTORY))


def wait_for_thread_count(expected_thread_count: int) -> int:
    """
    プロセスのスレッド数が期待値に収束するまで最大 0.5 秒待機する。
    終了直後のワーカースレッドはわずかな時間だけ /proc 上に残る場合があるため、短いポーリングで確認する。

    Args:
        expected_thread_count (int): 期待するスレッド数

    Returns:
        int: 待機終了時点のスレッド数
    """

    deadline = time.monotonic() + 0.5
    thread_count = count_process_threads()
    while thread_count != expected_thread_count and time.monotonic() < deadline:
        time.sleep(0.005)
        thread_count = count_process_threads()
    return thread_count


@pytest.fixture(scope="module")
def example_waveform() -> NDArray[np.float32]:
    """
    テスト全体で共有するサンプル音声波形を返す。

    Returns:
        NDArray[np.float32]: 16kHz のモノラル音声信号
    """

    return load_example_waveform()


@pytest.fixture
def single_thread_aligner() -> Generator[pydomino.Aligner, None, None]:
    """
    1スレッド設定の Aligner を生成し、テスト終了時にセッションを解放する。

    Yields:
        pydomino.Aligner: 1スレッド設定の Aligner インスタンス
    """

    aligner = pydomino.Aligner(num_threads=1)
    try:
        yield aligner
    finally:
        aligner.release()


@pytest.mark.parametrize("num_threads", [None, 0, 1, 2])
@pytest.mark.parametrize("min_aligned_timeframe", [1, 3, 5])
def test_alignment_matches_previous_release(
    example_waveform: NDArray[np.float32],
    num_threads: int | None,
    min_aligned_timeframe: int,
) -> None:
    """スレッド数の指定にかかわらず、アラインメント結果が既存リリースと一致することを確認する。"""

    aligner = pydomino.Aligner(num_threads=num_threads)
    try:
        result = aligner.align(example_waveform, PHONEMES, min_aligned_timeframe)
        assert result == build_expected_alignment(min_aligned_timeframe, len(example_waveform))
    finally:
        aligner.release()


def test_python_onnx_runtime(example_waveform: NDArray[np.float32]) -> None:
    """Python の ONNX Runtime でも同じ音声を異なる制約で並行して処理でき、解放後は再利用できない。"""

    runtime = pytest.importorskip("onnxruntime")
    options = runtime.SessionOptions()
    options.intra_op_num_threads = 2
    options.enable_cpu_mem_arena = True
    aligner = pydomino.Aligner(
        onnx_providers=[("CPUExecutionProvider", {})],
        allow_provider_fallback=False,
        cpu_num_threads=1,
        enable_cpu_mem_arena=False,
        onnx_session_options=options,
    )
    assert options.intra_op_num_threads == 1
    assert options.enable_cpu_mem_arena is False
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [
            pool.submit(aligner.align, example_waveform, PHONEMES, frames) for frames in (1, 3, 5)
        ]
        for frames, job in zip((1, 3, 5), jobs):
            assert job.result(timeout=10) == build_expected_alignment(frames, len(example_waveform))
    aligner.release()
    with pytest.raises(RuntimeError, match="released"):
        aligner.align(example_waveform, PHONEMES, 3)

    # 実行先だけを自動選択する場合は、指定済みの設定を引き継ぐ
    aligner = pydomino.Aligner(onnx_session_options=options)
    assert aligner.align(example_waveform, PHONEMES, 3) == build_expected_alignment(
        3, len(example_waveform)
    )
    assert options.intra_op_num_threads == 1
    assert options.enable_cpu_mem_arena is False
    aligner.release()

    # 未登録のプロバイダ名は、初期化失敗時のフォールバックを許可していても指定ミスとして扱う
    with pytest.raises(RuntimeError, match="UnknownExecutionProvider"):
        pydomino.Aligner(onnx_providers=["UnknownExecutionProvider"])


def test_native_cpu_options(example_waveform: NDArray[np.float32]) -> None:
    """Python の ONNX Runtime を追加しなくても CPU の並列度とメモリアリーナを設定できる。"""

    aligner = pydomino.Aligner(cpu_num_threads=1, enable_cpu_mem_arena=False)
    assert aligner.align(example_waveform, PHONEMES, 3) == build_expected_alignment(
        3, len(example_waveform)
    )
    aligner.release()

    # 旧引数でのみ 0 は既定のスレッド数を表す
    with pytest.raises(ValueError):
        pydomino.Aligner(cpu_num_threads=0)
    with pytest.raises(ValueError):
        pydomino.Aligner(onnx_providers=[])


def test_explicit_onnxfile_with_num_threads(example_waveform: NDArray[np.float32]) -> None:
    """カスタムモデルのファイルパス明示と num_threads の併用で正常に推論できることを確認する。"""

    model_path = Path(pydomino.__file__).parent / "onnx_model" / "phoneme_transition_model.onnx"
    aligner = pydomino.Aligner(str(model_path), num_threads=1)
    try:
        assert aligner.align(example_waveform, PHONEMES, 3) == build_expected_alignment(
            3,
            len(example_waveform),
        )
    finally:
        aligner.release()


def test_cached_waveform_reuse_across_different_phonemes(
    single_thread_aligner: pydomino.Aligner,
    example_waveform: NDArray[np.float32],
) -> None:
    """同一音声に対して異なる音素列や最小フレーム数で連続推論しても、音響モデル出力の再利用で正しい結果が返ることを確認する。"""

    first = single_thread_aligner.align(example_waveform, PHONEMES, 3)
    other_phonemes = single_thread_aligner.align(example_waveform, "a i u e o", 3)
    second = single_thread_aligner.align(example_waveform, PHONEMES, 5)
    assert first == build_expected_alignment(3, len(example_waveform))
    assert [phoneme for _, _, phoneme in other_phonemes] == ["pau", "a", "i", "u", "e", "o", "pau"]
    assert second == build_expected_alignment(5, len(example_waveform))


@pytest.mark.parametrize(
    "phonemes",
    [
        f"{PHONEMES} ",
        f" {PHONEMES}",
        f"{PHONEMES}\n",
        f"  {PHONEMES}  ",
    ],
)
def test_trailing_and_leading_whitespace(
    single_thread_aligner: pydomino.Aligner,
    example_waveform: NDArray[np.float32],
    phonemes: str,
) -> None:
    """先頭や末尾に空白・改行を含む音素列でも最終音素が重複せず同じ結果になることを確認する。"""

    assert single_thread_aligner.align(example_waveform, phonemes, 3) == build_expected_alignment(
        3,
        len(example_waveform),
    )


@pytest.mark.parametrize("phonemes", ["", " ", "\n", "pau", " pau "])
def test_empty_or_pause_only_phonemes(
    single_thread_aligner: pydomino.Aligner,
    example_waveform: NDArray[np.float32],
    phonemes: str,
) -> None:
    """空文字列や pau のみの音素列を渡したときに ValueError となることを確認する。"""

    with pytest.raises(ValueError):
        single_thread_aligner.align(example_waveform, phonemes, 3)


def test_short_audio_monotonic_boundaries(
    single_thread_aligner: pydomino.Aligner,
    example_waveform: NDArray[np.float32],
) -> None:
    """音素数に対してフレーム数が不足し最小フレーム数が 0 に縮小される短時間音声でも、全音素が単調非減少の時刻で返ることを確認する。"""

    # 内蔵モデルは音声の両端を 200 サンプルずつ反射パディングするため、201 サンプル以上の区間を用いる
    cases = [(240, 3), (320, 3), (800, 3), (len(example_waveform), 0)]
    alignments = [
        [
            single_thread_aligner.align(
                np.ascontiguousarray(example_waveform[4000 : 4000 + num_samples]),
                PHONEMES,
                min_aligned_timeframe,
            )
            for num_samples, min_aligned_timeframe in cases
        ]
        for _ in range(3)
    ]

    for case_index, (num_samples, _) in enumerate(cases):
        waveform = example_waveform[4000 : 4000 + num_samples]
        alignment = alignments[0][case_index]
        for repeated in alignments[1:]:
            assert repeated[case_index] == alignment
        assert [phoneme for _, _, phoneme in alignment] == EXPECTED_PHONEMES
        assert alignment[0][0] == 0.0
        assert alignment[-1][1] == float(np.float32(len(waveform)) / np.float32(16000))
        for (begin, end, _), (next_begin, _, _) in itertools.pairwise(alignment):
            assert begin <= end
            assert end == next_begin


@pytest.mark.parametrize(
    ("offset", "phonemes", "end_timeframes"),
    [
        (offset, phonemes, frames)
        for (offset, phonemes), frames in SHORT_AUDIO_END_TIMEFRAMES.items()
    ],
)
@pytest.mark.parametrize("min_aligned_timeframe", [0, 3])
def test_short_audio_optimal_frames(
    single_thread_aligner: pydomino.Aligner,
    example_waveform: NDArray[np.float32],
    offset: int,
    phonemes: str,
    end_timeframes: list[int],
    min_aligned_timeframe: int,
) -> None:
    """最小フレーム数が 0 の経路で、同一フレーム遷移を含む最適遷移フレームが選択されることを確認する。"""

    waveform = np.ascontiguousarray(example_waveform[offset : offset + 240])
    alignment = single_thread_aligner.align(waveform, phonemes, min_aligned_timeframe)
    expected_ends = [float(np.float32(frame) / np.float32(100)) for frame in end_timeframes]
    assert [end for _, end, _ in alignment[:-1]] == expected_ends


def test_empty_waveform_and_recovery(example_waveform: NDArray[np.float32]) -> None:
    """初回およびキャッシュ保持後の空音声入力が ValueError となり、その後も通常推論を継続できることを確認する。"""

    aligner = pydomino.Aligner(num_threads=1)
    try:
        with pytest.raises(ValueError):
            aligner.align(np.array([], dtype=np.float32), PHONEMES, 3)
        assert aligner.align(example_waveform, PHONEMES, 3) == build_expected_alignment(
            3,
            len(example_waveform),
        )
        with pytest.raises(ValueError):
            aligner.align(np.array([], dtype=np.float32), PHONEMES, 3)
    finally:
        aligner.release()


def test_negative_min_aligned_timeframe(
    single_thread_aligner: pydomino.Aligner,
    example_waveform: NDArray[np.float32],
) -> None:
    """負の最小フレーム数を指定したときに ValueError となることを確認する。"""

    with pytest.raises(ValueError):
        single_thread_aligner.align(example_waveform, PHONEMES, -1)


@pytest.mark.parametrize(
    "invalid_num_threads",
    [True, False, np.bool_(True), np.bool_(False), 2.0, np.float32(2.5), "1"],
)
def test_non_integer_num_threads(invalid_num_threads: Any) -> None:
    """num_threads に真偽値・浮動小数点数・文字列を渡したときに TypeError となることを確認する。"""

    with pytest.raises(TypeError):
        pydomino.Aligner(num_threads=invalid_num_threads)


@pytest.mark.parametrize(
    "invalid_num_threads",
    [True, False, np.bool_(True), np.bool_(False), 2.0, np.float32(2.5), "1"],
)
def test_non_integer_cpu_num_threads(invalid_num_threads: Any) -> None:
    """cpu_num_threads に真偽値・浮動小数点数・文字列を渡したときに TypeError となることを確認する。"""

    with pytest.raises(TypeError):
        pydomino.Aligner(cpu_num_threads=invalid_num_threads)


def test_cpu_num_threads_takes_precedence_over_num_threads() -> None:
    """cpu_num_threads と num_threads を併用したとき cpu_num_threads が優先されることを確認する。"""

    runtime = pytest.importorskip("onnxruntime")
    options = runtime.SessionOptions()
    aligner = pydomino.Aligner(
        cpu_num_threads=1,
        num_threads=4,
        onnx_session_options=options,
    )
    try:
        assert options.intra_op_num_threads == 1
    finally:
        aligner.release()


def test_invalid_waveform_inputs_raise_type_error(
    single_thread_aligner: pydomino.Aligner,
    example_waveform: NDArray[np.float32],
) -> None:
    """非連続配列・float64・2 次元配列を渡してもクラッシュせず TypeError となることを確認する。"""

    # 非連続なスライス (stride != 1)
    interleaved = np.empty(len(example_waveform) * 2, dtype=np.float32)
    interleaved[::2] = example_waveform
    strided_waveform = interleaved[::2]
    assert not strided_waveform.flags.c_contiguous
    with pytest.raises(TypeError):
        single_thread_aligner.align(strided_waveform, PHONEMES, 3)

    # float64
    float64_waveform = example_waveform.astype(np.float64)
    with pytest.raises(TypeError):
        single_thread_aligner.align(float64_waveform, PHONEMES, 3)  # type: ignore[arg-type]

    # 2 次元配列 (ステレオ音声の誤入力など)
    stereo_waveform = np.stack([example_waveform, example_waveform], axis=0)
    with pytest.raises(TypeError):
        single_thread_aligner.align(stereo_waveform, PHONEMES, 3)


def test_negative_num_threads() -> None:
    """負の num_threads を指定したときに ValueError となることを確認する。"""

    with pytest.raises(ValueError):
        pydomino.Aligner(num_threads=-1)


def test_num_threads_is_keyword_only() -> None:
    """num_threads を位置引数として渡したときに TypeError となることを確認する。"""

    with pytest.raises(TypeError):
        pydomino.Aligner(None, 1)  # type: ignore[misc]


def test_release_prevents_reuse_and_is_idempotent(
    example_waveform: NDArray[np.float32],
) -> None:
    """release() 後の align() が RuntimeError となり、複数回の release() や破棄でも安全に終了することを確認する。"""

    aligner = pydomino.Aligner(num_threads=1)
    aligner.release()
    with pytest.raises(RuntimeError):
        aligner.align(example_waveform, PHONEMES, 3)
    aligner.release()
    del aligner
    gc.collect()


def test_concurrent_align_calls_on_shared_instance(
    example_waveform: NDArray[np.float32],
) -> None:
    """同一の Aligner インスタンスへ複数スレッドから異なる音声・音素列を同時に渡してもキャッシュ競合せず結果が一致することを確認する。"""

    aligner = pydomino.Aligner(num_threads=1)
    short_waveform = np.ascontiguousarray(example_waveform[2000:5200])
    expected_full = build_expected_alignment(3, len(example_waveform))
    expected_short = aligner.align(short_waveform, "a i u", 3)

    def run_single(index: int) -> tuple[int, list[tuple[float, float, str]]]:
        """共有インスタンスで入力を交互に変えてアラインメントを実行する。"""

        if index % 2 == 0:
            return (index, aligner.align(example_waveform, PHONEMES, 3))
        return (index, aligner.align(short_waveform, "a i u", 3))

    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(run_single, range(16)))
        for index, result in results:
            if index % 2 == 0:
                assert result == expected_full
            else:
                assert result == expected_short
    finally:
        aligner.release()


def test_parallel_align_across_instances_releases_gil(
    example_waveform: NDArray[np.float32],
) -> None:
    """複数の Aligner インスタンスを別スレッドで実行した際、推論中に GIL が解放されて並行に進行することを確認する。"""

    check_gil_enabled: Callable[[], bool] | None = getattr(sys, "_is_gil_enabled", None)
    is_free_threaded = check_gil_enabled is not None and not check_gil_enabled()
    long_waveform = np.tile(example_waveform, 25)
    expected_example = build_expected_alignment(3, len(example_waveform))
    aligner_first = pydomino.Aligner(num_threads=1)
    aligner_second = pydomino.Aligner(num_threads=1)
    ready_barrier = threading.Barrier(2)
    probe_timestamps: list[float] = []
    second_result: list[tuple[float, float, str]] = []

    def run_long_alignment() -> tuple[float, float, list[tuple[float, float, str]]]:
        """長尺音声の推論を実行し、呼び出し前後の時刻とアラインメント結果を返す。"""

        ready_barrier.wait(timeout=10.0)
        start_time = time.perf_counter()
        alignment = aligner_first.align(long_waveform, PHONEMES, 3)
        end_time = time.perf_counter()
        return (start_time, end_time, alignment)

    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(run_long_alignment)
            ready_barrier.wait(timeout=10.0)
            while not future.done():
                if not second_result:
                    second_result = aligner_second.align(example_waveform, PHONEMES, 3)
                probe_timestamps.append(time.perf_counter())
                time.sleep(0.002)
            start_time, end_time, long_alignment = future.result()

        duration = end_time - start_time
        inner_start = start_time + duration * 0.2
        inner_end = start_time + duration * 0.8
        assert [phoneme for _, _, phoneme in long_alignment] == EXPECTED_PHONEMES
        assert second_result == expected_example
        assert any(inner_start <= timestamp <= inner_end for timestamp in probe_timestamps)
        if is_free_threaded and check_gil_enabled is not None:
            assert check_gil_enabled() is False
    finally:
        aligner_second.release()
        aligner_first.release()
        if is_free_threaded and check_gil_enabled is not None:
            assert check_gil_enabled() is False


@pytest.mark.skipif(
    not THREAD_DIRECTORY.is_dir(),
    reason="スレッド数を /proc から取得できる Linux 環境でのみ検証する",
)
def test_thread_pool_count_and_isolation() -> None:
    """num_threads に応じたワーカースレッド数と、別インスタンス・Python onnxruntime への非干渉を確認する。"""

    # onnxruntime が導入されている場合は先に import を済ませ、計測基準のスレッド数を安定させる
    try:
        ort: Any = importlib.import_module("onnxruntime")
    except ImportError:
        ort = None

    gc.collect()
    base_threads = count_process_threads()

    default_aligner = pydomino.Aligner()
    default_pool_threads = count_process_threads() - base_threads
    default_aligner.release()
    assert wait_for_thread_count(base_threads) == base_threads

    # 演算内スレッド数は呼び出し元スレッドを1本に含むため、追加されるワーカースレッドは指定値 - 1 本になる
    for num_threads, expected_workers in (
        (None, default_pool_threads),
        (0, default_pool_threads),
        (1, 0),
        (2, 1),
    ):
        aligner = pydomino.Aligner(num_threads=num_threads)
        assert count_process_threads() - base_threads == expected_workers
        aligner.release()
        assert wait_for_thread_count(base_threads) == base_threads

    # cpu_num_threads を優先し、別の既定インスタンスのスレッドプールには影響しない
    single_aligner = pydomino.Aligner(cpu_num_threads=1, num_threads=2)
    other_aligner = pydomino.Aligner()
    try:
        assert count_process_threads() - base_threads == default_pool_threads
    finally:
        other_aligner.release()
        single_aligner.release()
    assert wait_for_thread_count(base_threads) == base_threads

    if ort is not None:
        model_path = Path(pydomino.__file__).parent / "onnx_model" / "phoneme_transition_model.onnx"
        ort_session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        ort_threads = count_process_threads() - base_threads
        del ort_session
        gc.collect()
        assert wait_for_thread_count(base_threads) == base_threads

        single_aligner = pydomino.Aligner(num_threads=1)
        ort_session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        try:
            assert count_process_threads() - base_threads == ort_threads
        finally:
            del ort_session
            single_aligner.release()
        gc.collect()
        assert wait_for_thread_count(base_threads) == base_threads


@pytest.mark.skipif(
    not hasattr(os, "fork"), reason="os.fork() を利用できる POSIX 環境でのみ検証する"
)
@pytest.mark.parametrize("mode", ["release", "del", "exit"])
def test_dispose_in_forked_child(mode: str) -> None:
    """fork() した子プロセスで親由来の Aligner を破棄してもハングや異常終了が起きないことを確認する。"""

    result = subprocess.run(
        [sys.executable, "-c", FORK_SCRIPT, mode],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "child exit code: 0" in result.stdout


@pytest.mark.parametrize(
    ("output_format", "extension"),
    [("lab", ".lab"), ("TextGrid", ".TextGrid")],
)
def test_cli_generates_alignment_files(
    tmp_path: Path,
    output_format: str,
    extension: str,
) -> None:
    """python -m pydomino から同梱の domino CLI を起動し、lab および TextGrid ファイルを出力できることを確認する。"""

    wav_copy = tmp_path / "sample.wav"
    shutil.copyfile(EXAMPLE_WAV_PATH, wav_copy)
    output_path = tmp_path / f"sample{extension}"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pydomino",
            "--input_path",
            str(wav_copy),
            "--input_phoneme",
            PHONEMES,
            "--output_format",
            output_format,
            "--output_path",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert output_path.is_file()
    content = output_path.read_text(encoding="utf-8")
    assert "pau" in content
    assert "d" in content


def test_cli_returns_nonzero_on_invalid_input(tmp_path: Path) -> None:
    """domino CLI が入力検証エラー時に非 0 の終了コードを返すことを確認する。"""

    wav_copy = tmp_path / "sample.wav"
    shutil.copyfile(EXAMPLE_WAV_PATH, wav_copy)
    output_path = tmp_path / "sample.lab"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pydomino",
            "--input_path",
            str(wav_copy),
            "--input_phoneme",
            PHONEMES,
            "--min_frame",
            "-1",
            "--output_path",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert not output_path.exists()


def test_cli_accepts_equals_syntax_for_onnx_path(tmp_path: Path) -> None:
    """--onnx_path=パス 形式でモデルを明示しても引数が重複せず正常終了することを確認する。"""

    wav_copy = tmp_path / "sample.wav"
    shutil.copyfile(EXAMPLE_WAV_PATH, wav_copy)
    output_path = tmp_path / "sample.lab"
    model_path = Path(pydomino.__file__).parent / "onnx_model" / "phoneme_transition_model.onnx"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pydomino",
            f"--onnx_path={model_path}",
            "--input_path",
            str(wav_copy),
            "--input_phoneme",
            PHONEMES,
            "--output_path",
            str(output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert output_path.is_file()


def test_cli_returns_nonzero_when_output_cannot_be_written(tmp_path: Path) -> None:
    """存在しない親ディレクトリを出力先に指定したとき、domino CLI が非 0 の終了コードを返すことを確認する。"""

    wav_copy = tmp_path / "sample.wav"
    shutil.copyfile(EXAMPLE_WAV_PATH, wav_copy)
    missing_output_path = tmp_path / "nonexistent_dir" / "sample.lab"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pydomino",
            "--input_path",
            str(wav_copy),
            "--input_phoneme",
            PHONEMES,
            "--output_path",
            str(missing_output_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
