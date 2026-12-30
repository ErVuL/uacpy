// The part of star that a CUDA device takes over: the condensation of the
// elements, and the outgoing problems that precondition the iterations, from
// their factorisation to the sweep over the faces. Built without STAR_CUDA, or
// run where no device answers, open() is false and star does all of it itself;
// a call that fails on the device throws a Failure.

#ifndef STAR_CUDA_H
#define STAR_CUDA_H

#include <array>
#include <complex>
#include <memory>
#include <stdexcept>
#include <vector>

namespace star_cuda {

using Complex = std::complex<double>;

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Fields f and g of an element are coupled by the sum over its nodes of
//   c[xx] Xf Xg + c[xy] Xf Yg + c[yx] Yf Xg + c[yy] Yf Yg + c[mass] f g,
// X and Y being the derivatives along the reference axes; -1 where c is absent.
struct Coupling {
  int f, g, xx, xy, yx, yy, mass;
};

// The unknowns of a row of an outgoing problem: the edges of the layers, the
// port, the lines above and below, the given face. `element` and `layers` place
// the edge of the element and the two sides of each layer among them (or -1).
struct RowShape {
  int size = 0, n_port = 0, n_top = 0, n_bottom = 0, n_given = 0;
  int port = 0, given = 0;  // number of the first on the port and the given face
  std::vector<std::array<int, 2>> edges;
  std::vector<int> element, layers;
};

// Unknowns of a line that are on the port: [first, first + count) of the line.
struct OnPort {
  int first = 0, count = 0, port = 0;
};

struct Shape;  // what the problems of one numbering share

struct alignas(16) Entry {  // a term of a symmetric matrix, given once
  Complex value;
  int i, j;
};

// Outgoing problems to factorise, row after row.
struct Batch {
  struct Row {
    long element = -1;  // where its condensed element starts in `elements`
    long layer = -1;    // where rr, zz (and x in a solid) start in `layers`
    int first_entry = 0, n_entries = 0;
  };
  std::vector<std::shared_ptr<const Shape>> shapes;  // of each problem
  std::vector<Row> rows;
  std::vector<Complex> elements, layers;
  std::vector<Entry> entries;
  std::vector<int> first_line_entry;  // per problem and line, and the end
  std::vector<Entry> line_entries;
};

struct Problem;  // a factorised outgoing problem

// A face of the sweep: its problem, where the unknowns of its port and of the
// face before it are (or -1) in the vector of all faces.
struct Face {
  std::shared_ptr<const Problem> problem;
  std::vector<int> port, before;
};

#ifdef STAR_CUDA

// Whether a device answers. d: the differentiation matrix of the n nodes of an
// edge, row after row; lengths: of the outgoing layers.
bool open(int n, const double* d, const std::vector<Complex>& lengths);

// Condense elements of n_fields fields on their edges, at most capacity() at a
// time: fill input(), then read `matrix` and `growth`, large where an element
// needs pivoting across its lines.
struct Condensed {
  const Complex* matrix;
  const double* growth;
};
int capacity(int n_fields);
Complex* input(int n_fields, int count);
Condensed condense(int n_fields, int count, const std::vector<Coupling>& couplings);

std::shared_ptr<const Shape> make_shape(const std::vector<RowShape>& rows,
                                        const std::vector<int>& line_sizes,
                                        const std::vector<OnPort>& on_port);
std::vector<std::shared_ptr<const Problem>> factorise(const Batch& batch);

// Bytes of host memory held by a problem that did not fit on the device.
size_t host_bytes(const Problem& problem);

class Sweep {
 public:
  Sweep(const std::vector<Face>& faces, int n_unknowns);
  ~Sweep();
  // From the last face to the first: value on each face for the load on it and
  // what the faces beyond send back. `load` returns with that added.
  void inward(std::vector<Complex>& load, std::vector<Complex>& value);
  // From the first face to the last: adds what each sends to the next.
  void outward(std::vector<Complex>& value);

 private:
  struct Data;
  std::unique_ptr<Data> data_;
};

#else

inline bool open(int, const double*, const std::vector<Complex>&) { return false; }
struct Condensed {
  const Complex* matrix;
  const double* growth;
};
inline int capacity(int) { return 0; }
inline Complex* input(int, int) { return nullptr; }
inline Condensed condense(int, int, const std::vector<Coupling>&) { return {}; }
inline std::shared_ptr<const Shape> make_shape(const std::vector<RowShape>&,
                                               const std::vector<int>&,
                                               const std::vector<OnPort>&) {
  return nullptr;
}
inline std::vector<std::shared_ptr<const Problem>> factorise(const Batch&) { return {}; }
inline size_t host_bytes(const Problem&) { return 0; }
class Sweep {
 public:
  Sweep(const std::vector<Face>&, int) {}
  void inward(std::vector<Complex>&, std::vector<Complex>&) {}
  void outward(std::vector<Complex>&) {}
};

#endif

}  // namespace star_cuda

#endif
