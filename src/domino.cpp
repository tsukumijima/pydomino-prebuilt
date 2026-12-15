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
Aligner::Aligner(std::string const &path, int const N, int const num_threads)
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
  if (num_threads < 0) {
    throw std::invalid_argument("num_threads must be non-negative.");
  }
  // 明示したスレッド数はこのセッションのスレッドプールにだけ適用する (0 なら ONNX Runtime の既定値のまま)
  if (num_threads > 0) {
    session_options_.SetIntraOpNumThreads(num_threads);
  }
  session_ = Ort::Session(env_, std::filesystem::path(path).c_str(), session_options_);
  std::cout << "path: " << path << std::endl;
}

Aligner::~Aligner() { this->release(); }

void Aligner::release() {
#if !defined(_WIN32)
  // fork() した子プロセスには親のワーカースレッドが無く、セッションを破棄すると終了待ちで停止または異常終了する
  // 子プロセスではロックを取らず、ONNX Runtime オブジェクトの所有権だけを手放す
  if (::getpid() != owner_pid_) {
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
  if (!session_) {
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
  if (!is_cached_wav) {
    std::array<std::int64_t, 2> const wav_data_shape = {1, static_cast<std::int64_t>(wav_data_size)};
    Ort::Value inputs[] = {
        Ort::Value::CreateTensor(memory_info_, const_cast<float *>(wav_data), wav_data_size, wav_data_shape.data(),
                                 wav_data_shape.size()),
    };
    std::vector<Ort::Value> const outputs =
        session_.Run(run_options_, input_names, inputs, std::size(input_names), output_names, std::size(output_names));
    auto const transition_logprobs_shape = outputs[0].GetTensorTypeAndShapeInfo().GetShape();
    // 出力を先に写してから音声を記録し、途中で例外が出ても不完全なキャッシュを一致と判定しないようにする
    cached_wav_.clear();
    cached_num_timeframe_ = transition_logprobs_shape[1];
    cached_num_transition_ = transition_logprobs_shape[2];
    float const *const transition_logprobs = outputs[0].GetTensorData<float>();
    float const *const blank_logprobs = outputs[1].GetTensorData<float>();
    cached_transition_logprobs_.assign(transition_logprobs,
                                       transition_logprobs + cached_num_timeframe_ * cached_num_transition_);
    cached_blank_logprobs_.assign(blank_logprobs, blank_logprobs + cached_num_timeframe_);
    cached_wav_.assign(wav_data, wav_data + wav_data_size);
  }
  float const *const transition_logprobs = cached_transition_logprobs_.data();
  float const *const blank_logprobs = cached_blank_logprobs_.data();

  int const num_timeframe = static_cast<int>(cached_num_timeframe_);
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
  solve_viterbi(cached_num_timeframe_, cached_num_transition_, transition_logprobs, blank_logprobs,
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
