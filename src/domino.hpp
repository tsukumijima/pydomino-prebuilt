#pragma once

#include <onnxruntime_cxx_api.h>

#include <Eigen/Core>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <tuple>
#include <vector>

#if !defined(_WIN32)
#include <sys/types.h>
#endif

#include "phoneme_transition.hpp"

namespace domino {
class Aligner {
 public:
  Aligner(std::string const& path, int const N = 3, int const num_threads = 0);
  ~Aligner();
  Aligner(Aligner const&) = delete;
  Aligner& operator=(Aligner const&) = delete;

  void release();

  // std::vector<std::tuple<double, double, std::string>>: labデータの構造
  std::vector<std::tuple<double, double, std::string>> align_phonemes(Eigen::Ref<Eigen::VectorXf> const wav,
                                                                      std::string const& phonemes, int N = 0);
  std::vector<std::tuple<double, double, std::string>> align(float const* wav_data, std::size_t const wav_data_size,
                                                             std::vector<int> const& phonemes_index, int N = 0);

  std::vector<int> read_phonemes(std::filesystem::path const& file);
  std::vector<int> read_phonemes(std::string const& s);

 private:
  Ort::Env env_;
  Ort::SessionOptions session_options_;
  Ort::Session session_;
  Ort::MemoryInfo memory_info_;
  Ort::RunOptions run_options_;

  int const N_;
#if !defined(_WIN32)
  // セッションを作成したプロセスの ID (fork() した子プロセスかどうかを release() で判定する)
  pid_t const owner_pid_;
#endif
  PhonemeTransitionTokenizer tokenizer = PhonemeTransitionTokenizer();

  // 同じ音声を別の音素列で何度もアライメントする呼び出し方に備え、直前の音声と音響モデルの出力を保持する
  // 音響モデルの出力は音声だけで決まり、音素列は後段の Viterbi にしか使われないため、音声が一致すれば出力を再利用できる
  std::mutex cache_mutex_;
  std::vector<float> cached_wav_;
  std::vector<float> cached_transition_logprobs_;
  std::vector<float> cached_blank_logprobs_;
  std::int64_t cached_num_timeframe_ = 0;
  std::int64_t cached_num_transition_ = 0;
};
}  // namespace domino
