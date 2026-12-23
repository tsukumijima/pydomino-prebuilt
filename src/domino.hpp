#pragma once

#include <onnxruntime_cxx_api.h>

#include <Eigen/Core>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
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
  using Transitions = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using Inference = std::function<std::pair<Transitions, Eigen::VectorXf>(Eigen::Ref<const Eigen::VectorXf>)>;

  Aligner(std::string const& path, int const N = 3, int const num_threads = 0, bool const enable_cpu_mem_arena = true);
  explicit Aligner(Inference inference);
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
  // Python で作成したセッションもキャッシュと同じロックの内側で推論・解放する
  std::unique_ptr<Inference> inference_;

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
  Transitions cached_transition_logprobs_;
  Eigen::VectorXf cached_blank_logprobs_;
};
}  // namespace domino
