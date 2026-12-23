/* Pythonライブラリとコマンドコンソール両方のインタフェースを書く場所 */
#include "domino.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#include "phoneme_transition.hpp"
#include "viterbi.hpp"

namespace domino {
Aligner::Aligner(std::string const &path, int const N, int const num_threads, bool const enable_cpu_mem_arena)
    : env_(),
      session_options_(),
      session_(nullptr),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU)),
      run_options_(),
      N_(N)
#if !defined(_WIN32)
      ,
      owner_pid_(::getpid())
#endif
{
  // 明示したスレッド数はこのセッションのスレッドプールにだけ適用する (0 なら ONNX Runtime の既定値のまま)
  if (num_threads > 0) {
    session_options_.SetIntraOpNumThreads(num_threads);
  }
  // 長い音声の処理後に CPU の作業用メモリを保持したくない場合は、既定で有効なアリーナを無効にする
  if (!enable_cpu_mem_arena) {
    session_options_.DisableCpuMemArena();
  }
  session_ = Ort::Session(env_, std::filesystem::path(path).c_str(), session_options_);
  std::cout << "path: " << path << std::endl;
}

// Python の ONNX Runtime が推論する場合は、同梱のランタイムにはセッションを作成しない
Aligner::Aligner(Inference inference)
    : env_(nullptr),
      session_options_(nullptr),
      session_(nullptr),
      memory_info_(nullptr),
      run_options_(nullptr),
      inference_(std::make_unique<Inference>(std::move(inference))),
      N_(3)
#if !defined(_WIN32)
      ,
      owner_pid_(::getpid())
#endif
{}

Aligner::~Aligner() { this->release(); }

void Aligner::release() {
#if !defined(_WIN32)
  // fork() した子プロセスには親のワーカースレッドが無く、セッションを破棄すると終了待ちで停止または異常終了する
  // 子プロセスではロックを取らず、ONNX Runtime オブジェクトの所有権だけを手放す
  if (::getpid() != owner_pid_) {
    inference_.release();
    run_options_.release();
    memory_info_.release();
    session_.release();
    session_options_.release();
    env_.release();
    return;
  }
#endif

  // 推論と直列化したうえで空のハンドルを代入し、セッションとスレッドプールを解放する (複数回呼んでも二重解放にならない)
  std::lock_guard<std::mutex> const lock(cache_mutex_);
  inference_.reset();
  run_options_ = Ort::RunOptions(nullptr);
  memory_info_ = Ort::MemoryInfo(nullptr);
  session_ = Ort::Session(nullptr);
  session_options_ = Ort::SessionOptions(nullptr);
  env_ = Ort::Env(nullptr);
}

std::vector<std::tuple<double, double, std::string>> Aligner::align_phonemes(Eigen::Ref<Eigen::VectorXf> const wav_data,
                                                                             std::string const &phonemes, int N) {
  return this->align(wav_data.data(), wav_data.size(), Aligner::read_phonemes(phonemes), N);
}

std::vector<std::tuple<double, double, std::string>> Aligner::align(float const *wav_data,
                                                                    std::size_t const wav_data_size,
                                                                    std::vector<int> const &token_ids,
                                                                    int min_timeframe_per_1_phoneme) {
  constexpr char const *const input_names[] = {"input_waveform"};
  constexpr char const *const output_names[] = {"transition_logprobs", "blank_logprobs"};
  // NOTE: C++17以上が必須

  // 直前と同じ音声なら音響モデルを実行せず、保持している出力を使う (キャッシュは複数スレッドからの呼び出しに備えてロックで守る)
  std::lock_guard<std::mutex> const lock(cache_mutex_);
  if (!session_ && !inference_) {
    throw std::runtime_error("The alignment session has been released.");
  }
  if (wav_data == nullptr || wav_data_size == 0) {
    throw std::invalid_argument("waveform must not be empty.");
  }
  if (min_timeframe_per_1_phoneme < 0) {
    throw std::invalid_argument("min_aligned_timeframe must be non-negative.");
  }
  bool const is_cached_wav = cached_wav_.size() == wav_data_size &&
                             std::equal(cached_wav_.begin(), cached_wav_.end(), wav_data);
  // 例外発生時に別の音声の推論結果を返さないよう、出力を書き換える前にキャッシュを無効化する
  if (!is_cached_wav) {
    cached_wav_.clear();
    if (inference_) {
      std::tie(cached_transition_logprobs_, cached_blank_logprobs_) =
          (*inference_)(Eigen::Map<const Eigen::VectorXf>(wav_data, wav_data_size));
    } else {
      std::array<std::int64_t, 2> const wav_data_shape = {1, static_cast<std::int64_t>(wav_data_size)};
      Ort::Value inputs[] = {
          Ort::Value::CreateTensor(memory_info_, const_cast<float *>(wav_data), wav_data_size, wav_data_shape.data(),
                                   wav_data_shape.size()),
      };
      std::vector<Ort::Value> const outputs =
          session_.Run(run_options_, input_names, inputs, std::size(input_names), output_names, std::size(output_names));
      auto const transition_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
      auto const blank_shape = outputs[1].GetTensorTypeAndShapeInfo().GetShape();
      if (transition_shape.size() != 3 || transition_shape[0] != 1 || blank_shape.size() != 2 || blank_shape[0] != 1) {
        throw std::invalid_argument("Invalid alignment model output dimensions.");
      }
      cached_transition_logprobs_ = Eigen::Map<const Transitions>(
          outputs[0].GetTensorData<float>(), transition_shape[1], transition_shape[2]);
      cached_blank_logprobs_ = Eigen::Map<const Eigen::VectorXf>(outputs[1].GetTensorData<float>(), blank_shape[1]);
    }
    if (cached_transition_logprobs_.rows() != cached_blank_logprobs_.size()) {
      throw std::invalid_argument("Inconsistent alignment model frame counts.");
    }
    cached_wav_.assign(wav_data, wav_data + wav_data_size);
  }
  float const *const transition_logprobs = cached_transition_logprobs_.data();
  float const *const blank_logprobs = cached_blank_logprobs_.data();

  // カスタムモデルの語彙にない音素遷移で Viterbi が配列の範囲外を参照するのを防ぐ
  int const num_transition = static_cast<int>(cached_transition_logprobs_.cols());
  for (int const token : token_ids) {
    if (token < 0 || token >= num_transition) {
      throw std::invalid_argument("Phoneme transition not in model vocabulary.");
    }
  }
  int const num_timeframe = static_cast<int>(cached_transition_logprobs_.rows());
  if (num_timeframe <= 0) {
    throw std::invalid_argument("waveform is too short to produce any alignment timeframe.");
  }
  if (token_ids.size() > 1 &&
      static_cast<std::size_t>(min_timeframe_per_1_phoneme) * (token_ids.size() - 1) + 1 >
          static_cast<std::size_t>(num_timeframe)) {
    std::cout << "[warn] timeframe / phoneme is too large for alignment. " << std::endl;
    min_timeframe_per_1_phoneme = static_cast<int>((num_timeframe - 1) / (token_ids.size() - 1));
  }
  std::vector<int> transition_timeframes(token_ids.size(), 0);
  solve_viterbi(num_timeframe, num_transition, transition_logprobs, blank_logprobs,
                min_timeframe_per_1_phoneme, token_ids, transition_timeframes);

  // 音素遷移トークンの予測発生時刻を音素ラベル表現の形に変換する
  std::vector<std::tuple<double, double, std::string>> alignment;
  float begin_sec = 0.0;
  std::vector<std::string> phonemes = tokenizer.to_phonemes(token_ids);
  for (int i = 0; i < token_ids.size(); ++i) {
    alignment.push_back(std::make_tuple(begin_sec, float(transition_timeframes[i]) / 100, phonemes[i]));
    begin_sec = float(transition_timeframes[i]) / 100;
  }
  alignment.push_back(std::make_tuple(begin_sec, float(wav_data_size) / 16000, phonemes[token_ids.size()]));
  return alignment;
}

std::vector<int> Aligner::read_phonemes(std::filesystem::path const &file) {
  if (!std::filesystem::is_regular_file(file)) {
    throw std::runtime_error("file is not regular file: " + file.string());
  }
  std::ifstream ss{file};
  return tokenizer.read_phonemes(ss);
}

std::vector<int> Aligner::read_phonemes(std::string const &s) {
  std::istringstream ss{s};
  return tokenizer.read_phonemes(ss);
}
}  // namespace domino
