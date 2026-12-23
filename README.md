# pydomino-prebuilt

[![PyPI](https://img.shields.io/pypi/v/pydomino-prebuilt.svg)](https://pypi.python.org/pypi/pydomino-prebuilt)
[![Build and Publish Wheels](https://github.com/tsukumijima/pydomino-prebuilt/actions/workflows/build-wheels.yml/badge.svg)](https://github.com/tsukumijima/pydomino-prebuilt/actions/workflows/build-wheels.yml)
[![License](https://img.shields.io/badge/license-MIT-brightgreen.svg?style=flat)](LICENSE.md)

pydomino-prebuilt は、[pydomino](https://github.com/DwangoMediaVillage/pydomino) の事前ビルド済み wheels を PyPI に公開することを目的とした、[pydomino](https://github.com/DwangoMediaVillage/pydomino) の派生ライブラリです。

## Changes in this fork

- **パッケージ名を `pydomino-prebuilt` に変更**
  - ライブラリ名は `pydomino` から変更されておらず、[pydomino](https://github.com/DwangoMediaVillage/pydomino) 本家同様に `import pydomino` でインポートできる
  - [pydomino](https://github.com/DwangoMediaVillage/pydomino) 本家のドロップイン代替として利用できる
- **Windows・macOS (x64 / arm64)・Linux すべての事前ビルド済み wheels を PyPI に公開**
  - pydomino は C++ や CMake 、サブモジュールに依存しており、ビルド環境の構築難易度が比較的高い上に、PyPI には公開されていない
    - 特に Windows においては MSVC のインストールが必要となる
  - 事前ビルド済みの wheels を PyPI に公開することで、ビルド環境のない PC でも簡単にインストール可能にすることを意図している
- **明示的に Python 3.11 / 3.12 / 3.13 / 3.14 / 3.15 (free-threaded 版を含む) をサポート対象に追加**
  - v1.2.1-post3 以降で Python 3.14t / 3.15 に、v1.2.1-post4 以降で Python 3.15t に対応している
- **ONNX モデルを Wheel に同梱**
  - 学習済みモデル `phoneme_transition_model.onnx` は Wheel パッケージに同梱されており、pydomino-prebuilt と同時にインストールされる
  - これにより、利用者が毎回モデルファイルをダウンロードしたり、ファイルパスを指定する必要がなくなった
- **Python API の使いやすさを向上**
  - `pydomino.Aligner()` のコンストラクタで `onnxfile` パラメータを省略可能に変更した
  - `onnxfile` パラメータが指定されていない場合、自動的に内蔵の学習済みモデルが利用される
  - 従来通り、カスタムモデルのパス指定も可能
- **CLI の使いやすさを向上**
  - `domino` コマンドで `--onnx_path` オプションを省略可能に変更した
  - `--onnx_path` オプションが指定されていない場合、自動的に内蔵の学習済みモデルが利用される
  - 従来通り、カスタムモデルのパス指定も可能
- **同じ音声に対する繰り返しのアライメントを高速化** (v1.2.1-post2 以降)
  - `Aligner.align()` は直前に渡された音声と音響モデルの出力を保持し、同じ音声が渡された場合は音響モデルの推論を省略する
  - 音響モデルの出力は音声だけで決まり、音素列は後段の Viterbi 探索にしか使われないため、アライメント結果は従来と完全に同じ
  - 同じ音声に対して音素列だけを変えて何度もアライメントする用途 (休止の位置の候補を1つずつ試すなど) で、処理時間を大幅に短縮できる
- **ONNX Runtime の Execution Provider の指定・CUDA 推論に対応** (v1.2.1-post4 以降)
  - `pydomino.Aligner()` に `onnx_providers` や `onnx_session_options` を指定すれば、Python 環境の ONNX Runtime を使い、CUDA や DirectML で推論できるように改善した
  - 同梱の ONNX モデルに手動最適化と `onnxsim` による最適化を適用し、推論を高速化した
- **インスタンスごとのスレッド数指定に対応** (v1.2.1-post3 以降)
  - `pydomino.Aligner(cpu_num_threads=1)` のように、インスタンスごとの CPU 推論スレッド数を指定できるようにした（v1.2.1-post4 以降、旧 `num_threads` から `cpu_num_threads` へ改名し `enable_cpu_mem_arena` も追加）
- **マルチスレッドでの並列推論に対応** (v1.2.1-post3 以降)
  - `Aligner.align()` と `Aligner.release()` の実行中に GIL を解放するようにした
  - GIL の解放により、別々のスレッドで起動した複数の `Aligner` を競合することなく並列に推論可能となっている
- **パッケージメタデータの整理**
  - `pyproject.toml` にプロジェクトメタデータを統合し、現代的な Python パッケージ標準に準拠した構成に変更した
  - 適切な classifiers を追加し、対応 OS・Python バージョン・ライセンス情報などを明示するようにした

## Installation

下記コマンドを実行して、ライブラリをインストールできます。

```bash
pip install pydomino-prebuilt
```

## ONNX Runtime settings

**`pydomino.Aligner()` はデフォルトで同梱の ONNX Runtime を使い CPU 推論を行います。**  
CPU のスレッド数 (`cpu_num_threads`) とメモリアリーナの使用有無 (`enable_cpu_mem_arena`) は、同梱のランタイムでの推論かに関わらず指定できます。

### CUDA Inference

NVIDIA GPU で推論する場合は、対応する [CUDA と cuDNN](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements) を用意したうえで、別途 `onnxruntime-gpu` パッケージをインストールしてください。

```bash
pip install onnxruntime-gpu
```

```python
import pydomino

aligner = pydomino.Aligner(
    onnx_providers=["CUDAExecutionProvider"],
    allow_provider_fallback=False,
)
```

> [!NOTE]  
> 推論時の数値誤差により、CPU 推論時と CUDA 推論時で音素境界がわずかに変化する場合があります。

### Python ONNX Runtime Inference

`onnx_providers` または `onnx_session_options` を指定すると、Python 環境にインストールされた ONNX Runtime が利用されます。

- `onnx_providers`: Execution Provider 名を優先順に指定する（`[("CUDAExecutionProvider", {"device_id": 0})]` のようにオプション辞書も指定可能）
  - `onnx_session_options` と両方省略した場合は同梱の CPU 版 ONNX Runtime を利用する
  - `onnx_session_options` のみ指定して本引数を省略した場合は、`CUDAExecutionProvider` が利用可能なら優先し、続けて `CPUExecutionProvider` を選択する
- `allow_provider_fallback`: 最優先の Execution Provider で初期化や推論に失敗した際、後続プロバイダへのフォールバックを許可する (デフォルト: `True`)
- `onnx_session_options`: セッションの作成に使う `onnxruntime.SessionOptions` オブジェクト
  - `cpu_num_threads` や `enable_cpu_mem_arena` を併用した場合は、渡したオブジェクトの対応する属性が指定値で上書きされる

> [!TIP]  
> `pip install "pydomino-prebuilt[onnxruntime]"` を実行すると、CPU 版の ONNX Runtime を一緒にインストールできます。  
> CPU 推論のみであれば同梱のランタイムで推論できるため、追加のインストールは不要です。主にテスト用や、厳密に ONNX Runtime バージョンを統一したいケースでの利用を想定しています。  
> 上記のとおり、CUDA 版や DirectML 版の ONNX Runtime を利用する場合には、別途事前に各自で `onnxruntime-gpu` や `onnxruntime-directml` パッケージをインストールしてください。

-------

下記ならびに [docs/](docs/) 以下のドキュメントは、[pydomino](https://github.com/DwangoMediaVillage/pydomino) 本家のドキュメントを改変なしでそのまま引き継いでいます。  
これらのドキュメントの内容が pydomino-prebuilt にも通用するかは保証されません。

-------

# pydomino

`pydomino` は日本語音声に対して音素ラベルをアラインメントするためのツールです。GPUは不要です。
ライブラリとして Python から使うこともコマンドラインツールとしてコンソールから使うこともできます。
ドキュメントは [こちら](https://dwangomediavillage.github.io/pydomino/) からご覧いただけます。
技術の解説記事は [こちら](https://dmv.nico/ja/articles/domino_phoneme_transition/) からご覧いただけます

## Installation

### Requisites

- CMake
- Python >= 3.10 (miniconda etc.)
- Visual Studio >= 2019 (for Windows)

### Build & Install

#### Linux / Mac

```sh
git clone --recursive https://github.com/DwangoMediaVillage/pydomino
cd pydomino
pip install ./
```

また、下記のように直接 pip インストールもできます（コマンドラインツールもインストールされます。コマンドラインツールを使うときは、onnxファイルを指定する必要があります。`onnx_model/phoneme_transition_model.onnx` をダウンロードしてください）：

```sh
pip install git+https://github.com/DwangoMediaVillage/pydomino
```


#### Windows

`Anaconda Prompt (miniconda3)` 環境において MSVC の `vcvars64.bat` を利用してインストールします：

* `"C:\Program Files (x86)\Microsoft Visual Studio\2019\Professional\VC\Auxiliary\Build\vcvars64.bat"` or
* `"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"`.

```sh
# on `Anaconda Prompt (miniconda3)`
"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
git clone --recursive https://github.com/DwangoMediaVillage/pydomino
cd pydomino
pip install ./
```

また、下記のように直接 pip インストールもできます（コマンドラインツールもインストールされます。コマンドラインツールを使うときは、onnxファイルを指定する必要があります。`onnx_model/phoneme_transition_model.onnx` をダウンロードしてください）：

```sh
pip install git+https://github.com/DwangoMediaVillage/pydomino
```

## Run samples

### Python Library

```py
alignmer: pydomino.Aligner = pydomino.Aligner(path-to-model-file.onnx)

y: np.ndarray = librosa.load(path-to-wav-file, sr=16_000, mono=True, dtype=np.float32)[0]
p: list[str] = path-to-phoneme-file.read_text().split(" ")
z: list[tuple[float, float, str]] = alignmer.align(y, " ".join(p), 3) # [(start_time_sec, end_time_sec, phoneme_str)]
```

* `path-to-model-file.onnx` は事前学習済みの onnx モデルファイルです。
  * `onnx_model/phoneme_transition_model.onnx`にあります。
* `path-to-wav-file` はサンプリング周波数 16kHz のモノラル wav ファイルです。
* `path-to-phoneme-file` は音素を空白区切りしたテキストが格納されたファイルのパスです。
  * NOTE: 開始音素と終了音素は `pau` である必要があります。

`phonemes` に使える音素一覧は下記の通りです：

|       |      |     |      |     |      |     |      |      |      |
| ----- | ---- | --- | ---- | --- | ---- | --- | ---- | ---- | ---- |
| `pau` | `ry` | `r` | `my` | `m` | `ny` | `n` | `j`  | `z`  | `by` |
| `b`   | `dy` | `d` | `gy` | `g` | `ky` | `k` | `ch` | `ts` | `sh` |
| `s`   | `hy` | `h` | `v`  | `f` | `py` | `p` | `t`  | `y`  | `w`  |
| `N`   | `a`  | `i` | `u`  | `e` | `o`  | `I` | `U`  | `cl` |      |

### Console Application

上記のインストール手順における `pip install` により Cli ツールも自動でビルドされます。

ビルドされたツールは下記のようにして使えます：

```sh
domino \
    --input_path={path-to-wav-file} \
    --input_phoneme={path-to-phoneme-file} \
    --output_path={path-to-output-lab-file} \
    --onnx_path={path-to-output-onnx-file} \
    --min_frame=3
```

また ver 1.2.1 にて、TextGridファイルへの出力に対応いたしました。`--output_format=TextGrid` を付け加えると、出力が lab ファイルではなく TextGrid ファイルとなります。

```sh
domino \
    --input_path={path-to-wav-file} \
    --input_phoneme={path-to-phoneme-file} \
    --output_path={path-to-output-lab-file} \
    --onnx_path={path-to-output-onnx-file} \
    --output_format=TextGrid \
    --min_frame=3
```

onnxファイルは当組織で学習済みの `onnx_model/phoneme_transition_model.onnx` を用意していますのでお使いください

### label file format (.lab) とは

音素アラインメントの結果を表すフォーマットとしてよく使われるファイル形式です。

各行に音素の開始時刻と終了時刻 (いずれも単位は秒) と、そのときの音素が TAB 区切りで並んでいます：

```txt
0.000	0.000	pau
0.000	0.080	d
0.080	0.150	o
0.150	0.190	w
0.190	0.350	a
0.350	0.460	N
0.460	0.490	g
0.490	0.640	o
0.640	0.724	pau
```