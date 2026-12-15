#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>

#include "domino.hpp"

namespace py = pybind11;

PYBIND11_MODULE(pydomino_cpp, mod, py::mod_gil_not_used()) {
  py::class_<domino::Aligner>(mod, "Aligner_cpp")
      .def(
          py::init([](std::string const& path, int num_threads) {
            return std::make_unique<domino::Aligner>(path, 3, num_threads);
          }),
          py::arg("onnxfile"), py::arg("num_threads").noconvert() = 0)
      .def("align", &domino::Aligner::align_phonemes, py::call_guard<py::gil_scoped_release>())
      .def("release", &domino::Aligner::release, py::call_guard<py::gil_scoped_release>());
}
