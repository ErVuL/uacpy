// The CUDA side of star: see star_cuda.h.
//
// Every factorisation is a batch of small dense problems, one per block of
// threads. The lines of an outgoing problem are eliminated by cyclic reduction,
// every other one at a time, so that a solve takes some 2 log2(lines) steps; the
// sweep over the faces is one kernel whose blocks meet after each step. The
// matrices of the preconditioner are kept in single precision, made in double: in a
// soft solid the factors lose too many digits to be computed in single.

#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <algorithm>

#include "star_cuda.h"

namespace star_cuda {
namespace {

constexpr int kThreads = 128;  // of a block
constexpr int kLanes = 32;     // most threads that share an unknown of a solve
constexpr int kFewestLanes = 4;
constexpr int kMaxNodes = 9;        // of an edge
constexpr int kMaxLayers = 16;      //
constexpr int kMaxBlock = 28;       // unknowns: an edge between nodes, a fluid's and a solid's
constexpr int kMaxRow = 512;        // unknowns of a row
constexpr int kMaxLine = 56;        // unknowns of a line
constexpr int kMaxRoot = kThreads;  // unknowns of the last lines, inverted together
constexpr size_t kScratch = size_t(1) << 28;  // bytes of the matrices under work
constexpr size_t kReserve = size_t(3) << 28;  // bytes kept from the stored problems
constexpr size_t kSharedSpace = 44 << 10;     // bytes a launch may ask for, of the 48 K there are
constexpr size_t kRoundingBlocks = 4096;      // most blocks of threads that round the matrices
constexpr int kFacesPerLaunch = 256;          // a display's watchdog stops long kernels

// ---------------------------------------------------------------------------
// Device: complex numbers and dense blocks

template <class T>
struct alignas(2 * sizeof(T)) Number {
  T x, y;
};
template <class T>
__host__ __device__ Number<T> operator+(Number<T> a, Number<T> b) {
  return {a.x + b.x, a.y + b.y};
}
template <class T>
__host__ __device__ Number<T> operator-(Number<T> a, Number<T> b) {
  return {a.x - b.x, a.y - b.y};
}
template <class T>
__host__ __device__ Number<T> operator*(Number<T> a, Number<T> b) {
  return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
template <class T>
__host__ __device__ Number<T> operator*(T a, Number<T> b) {
  return {a * b.x, a * b.y};
}
// a + b c, in the four fused operations it takes.
template <class T>
__device__ Number<T> fused(Number<T> a, Number<T> b, Number<T> c) {
  return {fma(-b.y, c.y, fma(b.x, c.x, a.x)), fma(b.y, c.x, fma(b.x, c.y, a.y))};
}
template <class T>
__device__ T size2(Number<T> a) {
  return a.x * a.x + a.y * a.y;
}
template <class T>
__device__ Number<T> inverse(Number<T> a) {
  const T scale = 1 / (fabs(a.x) + fabs(a.y));
  const T x = a.x * scale, y = a.y * scale, s = scale / (x * x + y * y);
  return {x * s, -y * s};
}
using Double2 = Number<double>;
using Float2 = Number<float>;

// As much as the launch asks for: see workspace().
extern __shared__ Double2 shared_space[];

__constant__ double c_d[kMaxNodes][kMaxNodes];
__constant__ Double2 c_length[kMaxLayers];
__constant__ int c_nodes, c_layers;

// a, n by n with n <= kThreads, becomes its inverse: Gauss-Jordan elimination
// with row pivoting. `line` and `turned`, in shared memory, hold n numbers.
template <class T>
__device__ void invert(Number<T>* a, int n, Number<T>* line, int* turned) {
  const int t = threadIdx.x;
  for (int k = 0; k < n; k++) {
    if (t == 0) {
      int best = k;
      T most = size2(a[k + k * n]);
      for (int i = k + 1; i < n; i++) {
        const T size = size2(a[i + k * n]);
        if (size > most) most = size, best = i;
      }
      turned[k] = best;
    }
    __syncthreads();
    const int best = turned[k];
    if (best != k && t < n) {
      const Number<T> kept = a[k + t * n];
      a[k + t * n] = a[best + t * n];
      a[best + t * n] = kept;
    }
    __syncthreads();
    const Number<T> pivot = inverse(a[k + k * n]);
    __syncthreads();
    if (t < n) {
      line[t] = t == k ? Number<T>{0, 0} : a[t + k * n];
      a[k + t * n] = t == k ? pivot : pivot * a[k + t * n];
    }
    __syncthreads();
    for (int q = t; q < n * n; q += kThreads) {
      const int i = q % n, j = q / n;
      if (i == k) continue;
      const Number<T> minus = {-line[i].x, -line[i].y};
      a[q] = fused(j == k ? Number<T>{0, 0} : a[q], minus, a[k + j * n]);
    }
    __syncthreads();
  }
  for (int k = n - 1; k >= 0; k--) {
    const int other = turned[k];
    if (other != k && t < n) {
      const Number<T> kept = a[t + k * n];
      a[t + k * n] = a[t + other * n];
      a[t + other * n] = kept;
    }
    __syncthreads();
  }
}

// Eliminates the unknowns [start, start + n) of the symmetric matrix m, of which
// only the upper triangle is held, from those after them that they touch.
// Leaves the inverse of their block in `pivot`; returns the largest entry of
// what multiplies the eliminated rows.
template <class T>
__device__ T eliminate(Number<T>* m, int size, int start, int n, Number<T>* pivot,
                       Number<T>* solved, Number<T>* line, int* turned, int* touched) {
  const int t = threadIdx.x, after = start + n;
  for (int q = t; q < n * n; q += kThreads) {
    const int i = q % n, j = q / n;
    pivot[q] = m[start + min(i, j) + size_t(start + max(i, j)) * size];
  }
  __syncthreads();
  invert(pivot, n, line, turned);
  for (int q = after + t; q < size; q += kThreads) {
    bool any = false;
    for (int k = 0; k < n; k++) {
      const Number<T> v = m[start + k + size_t(q) * size];
      any |= v.x != 0 || v.y != 0;
    }
    touched[q] = any;
  }
  __syncthreads();
  if (t == 0) {
    int count = 0;
    for (int q = after; q < size; q++)
      if (touched[q]) touched[count++] = q;
    turned[0] = count;
  }
  __syncthreads();
  const int width = turned[0];
  T most = 0;
  for (int q = t; q < n * width; q += kThreads) {
    const int i = q % n;
    const Number<T>* right = m + start + size_t(touched[q / n]) * size;
    Number<T> sum = {0, 0};
    for (int k = 0; k < n; k++) sum = fused(sum, pivot[i + k * n], right[k]);
    solved[q] = sum;
    most = max(most, max(fabs(sum.x), fabs(sum.y)));
  }
  __syncthreads();
  // The upper triangle, folded into a rectangle.
  const int even = width % 2 == 0, rows = (width + 1) / 2, columns = width + even;
  for (int q = t; q < rows * columns; q += kThreads) {
    const int a = q % rows, b = q / rows;
    int i, j;
    if (even) {
      i = b > a ? a : width - 1 - a, j = b > a ? b - 1 : width - 1 - b;
    } else {
      i = b >= a ? a : width - a, j = b >= a ? b : width - 1 - b;
    }
    const Number<T>* left = m + start + size_t(touched[i]) * size;
    Number<T> sum = {0, 0};
    for (int k = 0; k < n; k++) sum = fused(sum, left[k], solved[k + j * n]);
    Number<T>& out = m[touched[i] + size_t(touched[j]) * size];
    out = out - sum;
  }
  __syncthreads();
  return most;
}

// ---------------------------------------------------------------------------
// Elements

// Entry of the matrix of an element: field f at node (a, b), g at (u, v).
__device__ Double2 element_entry(const Double2* c, const Coupling& s, int a, int b, int u, int v) {
  const int n = c_nodes, area = n * n;
  Double2 sum = c_d[u][a] * c_d[b][v] * c[s.xy * area + u * n + b] +
                c_d[a][u] * c_d[v][b] * c[s.yx * area + a * n + v];
  if (b == v && s.xx >= 0)
    for (int i = 0; i < n; i++) sum = sum + c_d[i][a] * c_d[i][u] * c[s.xx * area + i * n + b];
  if (a == u) {
    for (int j = 0; j < n; j++) sum = sum + c_d[j][b] * c_d[j][v] * c[s.yy * area + a * n + j];
    if (b == v && s.mass >= 0) sum = sum + c[s.mass * area + a * n + b];
  }
  return sum;
}

// order[q]: (node, field) of unknown q, those inside first, line after line.
__global__ void condense_elements(const Double2* input, int n_coefficients, int n_fields,
                                  const Coupling* couplings, const int* order, int n_inside,
                                  Double2* scratch, Double2* out, double* growth) {
  Double2* pivot = reinterpret_cast<Double2*>(shared_space);
  __shared__ Double2 line[kMaxBlock];
  __shared__ int turned[kMaxBlock], touched[2 * kMaxNodes * kMaxNodes];
  __shared__ double most[kThreads];
  const int n = c_nodes, size = n * n * n_fields, t = threadIdx.x;
  const Double2* c = input + size_t(blockIdx.x) * n_coefficients * n * n;
  Double2* m = scratch + size_t(blockIdx.x) * size * size;
  for (int q = t; q < size * size; q += kThreads) {
    const int i = q % size, j = q / size;
    if (i > j) continue;
    int p = order[i], r = order[j];
    if (p % n_fields > r % n_fields) {
      const int kept = p;
      p = r, r = kept;
    }
    const int f = p % n_fields, g = r % n_fields;
    const Coupling& s = couplings[f != g ? 2 : f];
    p /= n_fields, r /= n_fields;
    m[q] = element_entry(c, s, p / n, p % n, r / n, r % n);
  }
  __syncthreads();
  const int step = (n - 2) * n_fields;
  double largest = 0;
  for (int start = 0; start < n_inside; start += step)
    largest = max(largest, eliminate(m, size, start, step, pivot, pivot + step * step, line,
                                     turned, touched));
  const int edge = size - n_inside;
  Double2* result = out + size_t(blockIdx.x) * edge * edge;
  for (int q = t; q < edge * edge; q += kThreads) {
    const int i = q % edge, j = q / edge;
    result[q] = m[n_inside + min(i, j) + size_t(n_inside + max(i, j)) * size];
  }
  most[t] = largest;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < kThreads; i++) most[0] = max(most[0], most[i]);
    growth[blockIdx.x] = most[0];
  }
}

// ---------------------------------------------------------------------------
// Outgoing problems: their rows

struct RowTask {
  int size, n_edges, n_port, n_top, n_bottom, n_given;
  int element_size, layer_size;              // unknowns of a stamp: element, side of a layer
  const int *edges, *element, *layers;       // see RowShape
  const Double2 *element_data, *layer_data;  // or null
  const Entry* entries;
  int n_entries;
  Double2 *inverse, *to_port, *given;  // kept
  Double2 *top, *bottom, *across;      // for the elimination of the lines
};

// `apart`: where in the scratch of a row, instead of the shared memory, what an
// edge eliminates is held; 0 if it fits there.
__global__ void condense_rows(const RowTask* tasks, Double2* scratch, size_t stride, int largest,
                              size_t apart) {
  Double2* pivot = reinterpret_cast<Double2*>(shared_space);
  __shared__ Double2 line[kMaxBlock];
  __shared__ int turned[kMaxBlock], touched[kMaxRow];
  const RowTask& row = tasks[blockIdx.x];
  const int size = row.size, t = threadIdx.x;
  Double2* m = scratch + size_t(blockIdx.x) * stride;
  for (int q = t; q < size * size; q += kThreads) m[q] = {0, 0};
  __syncthreads();
  if (row.element_data) {
    const int n = row.element_size;
    for (int q = t; q < n * n; q += kThreads) {
      const int i = row.element[q % n], j = row.element[q / n];
      if (i >= 0 && i <= j)
        m[i + size_t(j) * size] = m[i + size_t(j) * size] + row.element_data[q];
    }
    __syncthreads();
  }
  if (row.layer_data) {
    // A layer is a linear element of complex length integrated at its midpoint.
    const int n = row.layer_size;
    const Double2 *rr = row.layer_data, *zz = rr + n;
    const Double2* x = n > c_nodes ? zz + n * n : nullptr;
    for (int l = 0; l < c_layers; l++) {
      const int* where = row.layers + 2 * n * l;
      const Double2 quarter = .25 * c_length[l], over = inverse(c_length[l]);
      for (int q = t; q < 4 * n * n; q += kThreads) {
        const int a = q % (2 * n), b = q / (2 * n), i = where[a], j = where[b];
        if (i < 0 || i > j) continue;
        const int u = a % n, v = b % n;
        const bool far_a = a >= n, far_b = b >= n;
        Double2 value = quarter * zz[u + v * n];
        if (u == v) value = far_a == far_b ? value + over * rr[u] : value - over * rr[u];
        if (x) {
          const Double2 here = .5 * x[u + v * n], turned_x = .5 * x[v + u * n];
          const Double2 change = far_a == far_b ? here + turned_x : here - turned_x;
          value = far_a ? value + change : value - change;
        }
        m[i + size_t(j) * size] = m[i + size_t(j) * size] + value;
      }
      __syncthreads();
    }
  }
  if (t == 0)
    for (int q = 0; q < row.n_entries; q++) {
      const Entry& e = row.entries[q];
      Double2& out = m[min(e.i, e.j) + size_t(max(e.i, e.j)) * size];
      out = out + *reinterpret_cast<const Double2*>(&e.value);
    }
  __syncthreads();
  Double2* s = apart ? m + apart : pivot + largest * largest;
  for (int k = 0; k < row.n_edges; k++)
    eliminate(m, size, row.edges[2 * k], row.edges[2 * k + 1], pivot, s, line, turned, touched);
  const int lines = row.n_top + row.n_bottom, rest = lines + row.n_given, np = row.n_port;
  const int first = size - rest;
  if (np) {
    eliminate(m, size, first - np, np, pivot, s, line, turned, touched);
    for (int q = t; q < np * np; q += kThreads) row.inverse[q] = pivot[q];
    for (int q = t; q < np * rest; q += kThreads) row.to_port[q] = {0, 0};
    __syncthreads();
    for (int q = t; q < np * turned[0]; q += kThreads)
      row.to_port[q % np + (touched[q / np] - first) * np] = Double2{0, 0} - s[q];
  }
  const Double2* r = m + first + size_t(first) * size;
  const auto at = [&](int i, int j) { return r[min(i, j) + size_t(max(i, j)) * size]; };
  const int nt = row.n_top, nb = row.n_bottom;
  for (int q = t; q < nt * nt; q += kThreads) row.top[q] = at(q % nt, q / nt);
  for (int q = t; q < nb * nb; q += kThreads) row.bottom[q] = at(nt + q % nb, nt + q / nb);
  for (int q = t; q < nt * nb; q += kThreads) row.across[q] = at(q % nt, nt + q / nt);
  for (int q = t; q < lines * row.n_given; q += kThreads)
    row.given[q] = at(q % lines, lines + q / lines);
}

// ---------------------------------------------------------------------------
// Outgoing problems: their lines, by cyclic reduction

struct SumTask {  // a line: what the rows above and below and the entries give it
  int size;
  Double2* matrix;
  const Double2* other;
  const Entry* entries;
  int n_entries;
};

__global__ void sum_lines(const SumTask* tasks) {
  const SumTask& line = tasks[blockIdx.x];
  const int n = line.size;
  for (int q = threadIdx.x; q < n * n; q += kThreads)
    line.matrix[q] = line.matrix[q] + line.other[q];
  __syncthreads();
  if (threadIdx.x) return;
  for (int q = 0; q < line.n_entries; q++) {
    const Entry& e = line.entries[q];
    const Double2 value = *reinterpret_cast<const Double2*>(&e.value);
    line.matrix[e.i + e.j * n] = line.matrix[e.i + e.j * n] + value;
    line.matrix[e.j + e.i * n] = line.matrix[e.j + e.i * n] + value;
  }
}

struct PivotTask {  // a line eliminated from the ones above and below that remain
  int size, n_above, n_below;
  const Double2 *matrix, *above, *below;   // couplings: above by line, line by below
  Double2 *inverse, *to_above, *to_below;  // kept
};

__global__ void pivot_lines(const PivotTask* tasks) {
  __shared__ Double2 line[kMaxLine];
  __shared__ int turned[kMaxLine];
  const PivotTask& task = tasks[blockIdx.x];
  const int n = task.size, t = threadIdx.x;
  Double2* a = task.inverse;
  for (int q = t; q < n * n; q += kThreads) a[q] = task.matrix[q];
  __syncthreads();
  invert(a, n, line, turned);
  for (int q = t; q < n * task.n_above; q += kThreads) {
    Double2 sum = {0, 0};
    for (int k = 0; k < n; k++)
      sum = fused(sum, a[q % n + k * n], task.above[q / n + k * task.n_above]);
    task.to_above[q] = sum;
  }
  for (int q = t; q < n * task.n_below; q += kThreads) {
    Double2 sum = {0, 0};
    for (int k = 0; k < n; k++) sum = fused(sum, a[q % n + k * n], task.below[k + (q / n) * n]);
    task.to_below[q] = sum;
  }
}

struct UpdateTask {  // a line that remains, and the eliminated ones next to it
  int size;
  Double2* matrix;
  int n_up, n_down, n_next;
  const Double2 *up, *up_solved;      // coupling (up by line) and its solution
  const Double2 *down, *down_solved;  // coupling (line by down) and its solution
  const Double2* next_solved;         // the solution of the one below towards the next
  Double2* next;                      // coupling to the next line that remains
};

__global__ void update_lines(const UpdateTask* tasks) {
  const UpdateTask& task = tasks[blockIdx.x];
  const int n = task.size, t = threadIdx.x;
  for (int q = t; q < n * n; q += kThreads) {
    const int i = q % n, j = q / n;
    Double2 sum = {0, 0};
    for (int k = 0; k < task.n_up; k++)
      sum = fused(sum, task.up[k + i * task.n_up], task.up_solved[k + j * task.n_up]);
    for (int k = 0; k < task.n_down; k++)
      sum = fused(sum, task.down[i + k * n], task.down_solved[k + j * task.n_down]);
    task.matrix[q] = task.matrix[q] - sum;
  }
  for (int q = t; q < n * task.n_next; q += kThreads) {
    Double2 sum = {0, 0};
    for (int k = 0; k < task.n_down; k++)
      sum = fused(sum, task.down[q % n + k * n], task.next_solved[k + (q / n) * task.n_down]);
    task.next[q] = Double2{0, 0} - sum;
  }
}

struct BlockTask {  // copies a block, and its transpose across the diagonal
  int rows, columns, size;
  const Double2* from;
  Double2 *to, *across;  // in a matrix of `size` rows; across may be null
};

__global__ void copy_blocks(const BlockTask* tasks) {
  const BlockTask& task = tasks[blockIdx.x];
  for (int q = threadIdx.x; q < task.rows * task.columns; q += kThreads) {
    const int i = q % task.rows, j = q / task.rows;
    task.to[i + j * task.size] = task.from[q];
    if (task.across) task.across[j + i * task.size] = task.from[q];
  }
}

struct RootTask {  // the last lines
  int size;
  Double2* matrix;  // becomes its inverse
};

__global__ void invert_roots(const RootTask* tasks) {
  __shared__ Double2 line[kMaxRoot];
  __shared__ int turned[kMaxRoot];
  const RootTask& task = tasks[blockIdx.x];
  invert(task.matrix, task.size, line, turned);
}

__global__ void round_off(const Double2* from, size_t count, Float2* to) {
  const size_t threads = size_t(gridDim.x) * kThreads;
  for (size_t q = size_t(blockIdx.x) * kThreads + threadIdx.x; q < count; q += threads)
    to[q] = {float(from[q].x), float(from[q].y)};
}

// ---------------------------------------------------------------------------
// The sweep. The solve of a problem is a list of steps, each a set of unknowns
// that can be found in any order, each a sum over columns. An unknown reads its
// plan in two loads, and shares its columns among the lanes free at that step:
// the time of a step is that of the loads that wait for one another.

enum Space { kWork, kPort, kBefore };  // where a vector is

// The vectors of the sweep need more than single precision, and double is slow
// on most devices: a number is the unevaluated sum of two floats, some 48 bits.
struct alignas(16) Wide {
  float x, y, x_low, y_low;
};

// (high, low) += value + error, value being rounded into high exactly.
__device__ void accumulate(float& high, float& low, float value, float error) {
  const float sum = high + value, back = sum - high;
  low += (high - (sum - back)) + (value - back) + error;
  high = sum;
}
// (high, low) += a (b, b_low)
__device__ void accumulate_product(float& high, float& low, float a, float b, float b_low) {
  const float product = a * b;
  accumulate(high, low, product, fmaf(a, b, -product) + a * b_low);
}
__device__ void add_product(Wide& sum, Float2 a, const Wide& v) {
  accumulate_product(sum.x, sum.x_low, a.x, v.x, v.x_low);
  accumulate_product(sum.x, sum.x_low, -a.y, v.y, v.y_low);
  accumulate_product(sum.y, sum.y_low, a.x, v.y, v.y_low);
  accumulate_product(sum.y, sum.y_low, a.y, v.x, v.x_low);
}
__device__ void add(Wide& sum, const Wide& v) {
  accumulate(sum.x, sum.x_low, v.x, v.x_low);
  accumulate(sum.y, sum.y_low, v.y, v.y_low);
}
__device__ Wide rounded(const Wide& v) {
  const float x = v.x + v.x_low, y = v.y + v.y_low;
  return {x, y, v.x_low - (x - v.x), v.y_low - (y - v.y)};
}

Wide wide(Complex v) {
  const float x = float(v.real()), y = float(v.imag());
  return {x, y, float(v.real() - x), float(v.imag() - y)};
}
Complex narrow(const Wide& v) { return {double(v.x) + v.x_low, double(v.y) + v.y_low}; }

struct alignas(16) Unknown {
  int out;           // where it goes
  int first_column;  //
  short n_columns, row;
  char space;
  bool adds;
};

struct alignas(16) Column {  // sign M[matrix + row down] v[in], or sign v[in + row] if matrix < 0
  int matrix, down;          //
  int in;                    //
  short space, sign;
};

struct Schedule {  // of one direction
  const Unknown* unknowns;
  const Column* columns;
  const int* starts;  // of each step
  int n_steps;
};

struct FaceData {
  Schedule schedule;
  const Float2* matrices;
  const int *port, *before;
};

__global__ void sweep_faces(const FaceData* faces, int n_faces, Wide* work, const Wide* load,
                            Wide* value, Wide* before) {
  const cooperative_groups::grid_group grid = cooperative_groups::this_grid();
  const int threads = gridDim.x * kThreads, me = blockIdx.x * kThreads + threadIdx.x;
  for (int f = 0; f < n_faces; f++) {
    const FaceData face = faces[f];
    const Schedule& s = face.schedule;
    int end = s.starts[0];
    for (int step = 0; step < s.n_steps; step++) {
      const int start = end;
      end = s.starts[step + 1];
      int lanes = kLanes;
      while (lanes > kFewestLanes && (end - start) * lanes > threads) lanes /= 2;
      const int lane = me % lanes;
      const unsigned mask = (lanes == 32 ? ~0u : (1u << lanes) - 1) << (me % 32 / lanes * lanes);
      for (int q = start + me / lanes; q < end; q += threads / lanes) {
        const Unknown u = s.unknowns[q];
        Wide sum = {0, 0, 0, 0};
        for (int c = lane; c < u.n_columns; c += lanes) {
          const Column column = s.columns[u.first_column + c];
          int at = column.in + (column.matrix < 0 ? u.row : 0);
          const Wide* from = work;
          if (column.space != kWork) {
            at = (column.space == kPort ? face.port : face.before)[at];
            from = column.space == kPort ? load : before;
            if (at < 0) continue;
          }
          Float2 a = {1, 0};
          if (column.matrix >= 0) a = face.matrices[column.matrix + u.row * column.down];
          add_product(sum, float(column.sign) * a, from[at]);
        }
        for (int h = lanes / 2; h > 0; h /= 2) {
          const Wide other = {__shfl_xor_sync(mask, sum.x, h), __shfl_xor_sync(mask, sum.y, h),
                              __shfl_xor_sync(mask, sum.x_low, h),
                              __shfl_xor_sync(mask, sum.y_low, h)};
          add(sum, other);
        }
        if (lane) continue;
        int at = u.out;
        Wide* out = work;
        if (u.space != kWork) {
          at = (u.space == kPort ? face.port : face.before)[at];
          out = u.space == kPort ? value : before;
          if (at < 0) continue;
        }
        if (u.adds) add(sum, out[at]);
        out[at] = rounded(sum);
      }
      grid.sync();
    }
  }
}

// ---------------------------------------------------------------------------
// Host: memory

void check(cudaError_t code, const char* what) {
  if (code != cudaSuccess) throw Failure(std::string(what) + ": " + cudaGetErrorString(code));
}

// Memory of the device, or page-locked on the host and seen from both.
struct Memory {
  void* data = nullptr;
  size_t bytes = 0;
  bool on_host = false;

  Memory() = default;
  Memory(size_t size, bool host) : bytes(size), on_host(host) {
    if (size)
      check(host ? cudaMallocHost(&data, size) : cudaMalloc(&data, size), "allocation of memory");
  }
  Memory(const Memory&) = delete;
  Memory& operator=(const Memory&) = delete;
  Memory& operator=(Memory&& other) noexcept {
    std::swap(data, other.data);
    std::swap(bytes, other.bytes);
    std::swap(on_host, other.on_host);
    return *this;
  }
  ~Memory() {
    if (data) on_host ? cudaFreeHost(data) : cudaFree(data);
  }
  // At least `size` bytes; what it held is lost if it grows.
  template <class T>
  T* reserve(size_t count, bool host = false) {
    if (count * sizeof(T) > bytes) {
      *this = Memory();
      *this = Memory(count * sizeof(T), host);
    }
    return static_cast<T*>(data);
  }
};

template <class T>
T* upload(Memory& to, const T* from, size_t count) {
  T* out = to.reserve<T>(std::max<size_t>(count, 1));
  if (count) check(cudaMemcpy(out, from, count * sizeof(T), cudaMemcpyHostToDevice), "copy");
  return out;
}
template <class T>
T* upload(Memory& to, const std::vector<T>& from) {
  return upload(to, from.data(), from.size());
}

// Bytes of shared memory to eliminate blocks of up to n unknowns from matrices of
// up to `size`: small ones let more blocks of threads run together.
template <class T>
size_t workspace(int n, int size) {
  return sizeof(T) * n * size;  // n by n, and n by what is left
}

int g_nodes = 0, g_layers = 0;

}  // namespace

bool open(int n, const double* d, const std::vector<Complex>& lengths) {
  int devices = 0;
  if (n > kMaxNodes || lengths.size() > size_t(kMaxLayers)) return false;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return false;
  int cooperative = 0;
  if (cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, 0) != cudaSuccess ||
      !cooperative)
    return false;
  size_t free = 0, total = 0;
  if (cudaMemGetInfo(&free, &total) != cudaSuccess || free < 2 * kReserve) return false;
  double table[kMaxNodes][kMaxNodes] = {};
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) table[i][j] = d[i * n + j];
  Double2 values[kMaxLayers] = {};
  g_nodes = n, g_layers = int(lengths.size());
  for (int l = 0; l < g_layers; l++) values[l] = {lengths[l].real(), lengths[l].imag()};
  check(cudaMemcpyToSymbol(c_d, table, sizeof table), "copy");
  check(cudaMemcpyToSymbol(c_length, values, sizeof values), "copy");
  check(cudaMemcpyToSymbol(c_nodes, &g_nodes, sizeof g_nodes), "copy");
  check(cudaMemcpyToSymbol(c_layers, &g_layers, sizeof g_layers), "copy");
  return true;
}

// ---------------------------------------------------------------------------
// Host: elements

namespace {
struct ElementMemory {
  Memory input, device_input, scratch, device_out, out, device_growth, growth, order, couplings;
};
ElementMemory& element_memory() {
  static ElementMemory* memory = new ElementMemory;  // outlives the driver's own cleaning
  return *memory;
}
int coefficient_count(int n_fields) { return n_fields == 1 ? 4 : 10; }
}  // namespace

int capacity(int n_fields) {
  const size_t size = g_nodes * g_nodes * n_fields;
  return int(kScratch / (size * size * sizeof(Double2)));
}

Complex* input(int n_fields, int count) {
  return element_memory().input.reserve<Complex>(
      size_t(count) * coefficient_count(n_fields) * g_nodes * g_nodes, true);
}

Condensed condense(int n_fields, int count, const std::vector<Coupling>& couplings) {
  ElementMemory& memory = element_memory();
  const int n = g_nodes, size = n * n * n_fields, inside = (n - 2) * (n - 2) * n_fields;
  const int edge = size - inside, n_coefficients = coefficient_count(n_fields);
  std::vector<int> order, outside;
  for (int a = 0; a < n; a++)
    for (int b = 0; b < n; b++)
      for (int f = 0; f < n_fields; f++) {
        const bool in = a > 0 && a < n - 1 && b > 0 && b < n - 1;
        (in ? order : outside).push_back((a * n + b) * n_fields + f);
      }
  order.insert(order.end(), outside.begin(), outside.end());
  const Double2* c = upload(memory.device_input, static_cast<const Double2*>(memory.input.data),
                            size_t(count) * n_coefficients * n * n);
  const size_t results = size_t(count) * edge * edge;
  Double2* out = memory.device_out.reserve<Double2>(results);
  double* growth = memory.device_growth.reserve<double>(count);
  condense_elements<<<count, kThreads, workspace<Double2>((n - 2) * n_fields, size)>>>(
      c, n_coefficients, n_fields, upload(memory.couplings, couplings),
      upload(memory.order, order), inside,
      memory.scratch.reserve<Double2>(size_t(count) * size * size), out, growth);
  check(cudaGetLastError(), "condensation of the elements");
  Condensed host = {memory.out.reserve<Complex>(results, true),
                    memory.growth.reserve<double>(count, true)};
  check(cudaMemcpy(memory.out.data, out, results * sizeof(Double2), cudaMemcpyDeviceToHost),
        "copy");
  check(cudaMemcpy(memory.growth.data, growth, count * sizeof(double), cudaMemcpyDeviceToHost),
        "copy");
  return host;
}

// ---------------------------------------------------------------------------
// Host: what the problems of one numbering share

struct Shape {
  struct Line {              // offsets in the stored matrices
    int size, above, below;  // lines it is eliminated from, or -1
    int inverse, to_above, to_below;
  };
  struct Link {  // coupling of two lines at some level
    int upper, lower;
    size_t matrix;
  };
  struct Level {
    std::vector<int> eliminated, remaining;
    std::vector<int> link_above, link_below;  // of each eliminated line, or -1
    std::vector<int> next;                    // new link below each remaining line, or -1
  };
  std::vector<RowShape> rows;
  std::vector<int> inverse, to_port, given;  // offsets of the blocks of each row
  std::vector<Line> lines;
  std::vector<Link> links;  // the first ones are the rows
  std::vector<Level> levels;
  std::vector<int> root, root_links;  // the lines that remain, inverted together
  int root_size = 0, root_inverse = 0;
  std::vector<size_t> top, bottom;   // matrices of the lines, before their sum
  size_t stored = 0, temporary = 0;  // numbers per problem
  Memory maps, unknowns, columns, starts;
  std::vector<int> edges_at, element_at, layers_at;  // in maps
  Schedule inward, outward;
  int work = 0, largest_step = 0;
};

namespace {

struct Term {               // rows [first, first + rows) of an operation receive
  int matrix, right, down;  // sign M[matrix + i down + j right] v[in + j], or
  int in, count;            // sign v[in + i] if matrix < 0
  int first, rows;
  int space;
  int sign;
};

// Builder of the two schedules of a shape.
struct Scheduler {
  std::vector<Unknown> unknowns;
  std::vector<Column> columns;
  std::vector<int> starts;
  int step_start = 0, largest = 0;

  // Unknowns [out, out + size): the sum of the terms, added to them if `adds`.
  void operation(int out, int space, int size, bool adds, const std::vector<Term>& terms) {
    if (size == 0 || (adds && terms.empty())) return;
    // Cut where a term starts or ends, each part having its own columns.
    std::vector<int> cuts = {0, size};
    for (const Term& t : terms) cuts.insert(cuts.end(), {t.first, t.first + t.rows});
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    for (size_t part = 0; part + 1 < cuts.size(); part++) {
      const int start = cuts[part], first_column = int(columns.size());
      for (const Term& t : terms) {
        if (start < t.first || start >= t.first + t.rows) continue;
        const int skip = start - t.first;
        const short where = short(t.space), sign = short(t.sign);
        if (t.matrix < 0) columns.push_back({-1, 0, t.in + skip, where, sign});
        for (int j = 0; j < t.count && t.matrix >= 0; j++)
          columns.push_back(
              {t.matrix + skip * t.down + j * t.right, t.down, t.in + j, where, sign});
      }
      const short count = short(columns.size() - first_column);
      for (int i = start; i < cuts[part + 1]; i++)
        unknowns.push_back({out + i, first_column, count, short(i - start), char(space), adds});
    }
  }
  void step() {  // ends the step
    const int count = int(unknowns.size()) - step_start;
    if (count == 0) return;
    largest = std::max(largest, count);
    starts.push_back(step_start = int(unknowns.size()));
  }
};

}  // namespace

std::shared_ptr<const Shape> make_shape(const std::vector<RowShape>& rows,
                                        const std::vector<int>& line_sizes,
                                        const std::vector<OnPort>& on_port) {
  auto out = std::make_shared<Shape>();
  Shape& s = *out;
  s.rows = rows;
  const int n_rows = int(rows.size()), n_lines = int(line_sizes.size());
  const auto store = [&](size_t count) {
    const size_t at = s.stored;
    s.stored += count;
    return int(at);
  };
  const auto hold = [&](size_t count) {
    const size_t at = s.temporary;
    s.temporary += count;
    return at;
  };
  std::vector<int> maps;
  for (const RowShape& row : rows) {
    const int lines = row.n_top + row.n_bottom;
    if (row.size > kMaxRow) throw Failure("a row is too large");
    int block = row.n_port;
    for (const auto& edge : row.edges) block = std::max(block, edge[1]);
    if (block > kMaxBlock) throw Failure("an edge is too large");
    s.inverse.push_back(store(row.n_port * row.n_port));
    s.to_port.push_back(store(row.n_port * (lines + row.n_given)));
    s.given.push_back(store(lines * row.n_given));
    s.edges_at.push_back(int(maps.size()));
    for (const auto& edge : row.edges) maps.insert(maps.end(), edge.begin(), edge.end());
    s.element_at.push_back(int(maps.size()));
    maps.insert(maps.end(), row.element.begin(), row.element.end());
    s.layers_at.push_back(int(maps.size()));
    maps.insert(maps.end(), row.layers.begin(), row.layers.end());
  }
  upload(s.maps, maps);
  for (int l = 0; l < n_lines; l++) {
    const size_t area = size_t(line_sizes[l]) * line_sizes[l];
    s.lines.push_back({line_sizes[l], -1, -1, 0, 0, 0});
    s.top.push_back(hold(area));
    s.bottom.push_back(hold(area));
  }
  // Cyclic reduction: at each level every other line that remains.
  std::vector<int> left(n_lines), link(n_lines, -1);  // link below each line
  for (int l = 0; l < n_lines; l++) left[l] = l;
  for (int l = 0; l + 1 < n_lines; l++) {
    link[l] = l;
    s.links.push_back({l, l + 1, hold(size_t(line_sizes[l]) * line_sizes[l + 1])});
  }
  const auto unknowns_left = [&] {
    int sum = 0;
    for (int l : left) sum += line_sizes[l];
    return sum;
  };
  while (left.size() > 1 && unknowns_left() > kMaxRoot) {
    Shape::Level level;
    std::vector<int> onward(n_lines, -1);
    for (size_t i = 0; i < left.size(); i++) {
      if (i % 2 == 0) {
        level.remaining.push_back(left[i]);
        continue;
      }
      Shape::Line& line = s.lines[left[i]];
      line.above = i > 0 ? left[i - 1] : -1;
      line.below = i + 1 < left.size() ? left[i + 1] : -1;
      const int size = line.size;
      line.inverse = store(size * size);
      line.to_above = store(line.above < 0 ? 0 : size * line_sizes[line.above]);
      line.to_below = store(line.below < 0 ? 0 : size * line_sizes[line.below]);
      level.eliminated.push_back(left[i]);
      level.link_above.push_back(line.above < 0 ? -1 : link[line.above]);
      level.link_below.push_back(line.below < 0 ? -1 : link[left[i]]);
      if (line.above >= 0 && line.below >= 0) {
        onward[line.above] = int(s.links.size());
        s.links.push_back({line.above, line.below,
                           hold(size_t(line_sizes[line.above]) * line_sizes[line.below])});
      }
    }
    for (int l : level.remaining) level.next.push_back(onward[l]);
    link = onward;
    left = level.remaining;
    s.levels.push_back(level);
  }
  s.root = left;
  for (int l : left) s.root_links.push_back(link[l]);
  s.root_size = unknowns_left();
  s.root_inverse = store(size_t(s.root_size) * s.root_size);
  if (*std::max_element(line_sizes.begin(), line_sizes.end()) > kMaxLine)
    throw Failure("a line is too large");

  // The solves. Work: right-hand sides of the lines, then their values.
  std::vector<int> at(n_lines + 1, 0);
  for (int l = 0; l < n_lines; l++) at[l + 1] = at[l] + line_sizes[l];
  const int values = at[n_lines];
  s.work = 2 * values;
  Scheduler plan;
  const auto direction = [&](bool inward) {
    const size_t first = plan.starts.size();
    plan.starts.push_back(plan.step_start = int(plan.unknowns.size()));
    for (int l = 0; l < n_lines; l++) {
      std::vector<Term> terms;
      for (int side = 0; side < 2; side++) {  // the rows below and above the line
        const int e = l - side;
        if (e < 0 || e >= n_rows) continue;
        const RowShape& row = rows[e];
        const int lines = row.n_top + row.n_bottom, skip = side ? row.n_top : 0;
        if (inward && row.n_port)
          terms.push_back({s.to_port[e] + skip * row.n_port, 1, row.n_port, row.port, row.n_port,
                           0, line_sizes[l], kPort, 1});
        if (!inward && row.n_given)
          terms.push_back({s.given[e] + skip, lines, 1, row.given, row.n_given, 0, line_sizes[l],
                           kBefore, -1});
      }
      const OnPort& port = on_port[l];
      if (inward && port.count)
        terms.push_back({-1, 0, 0, port.port, 0, port.first, port.count, kPort, 1});
      plan.operation(at[l], kWork, line_sizes[l], false, terms);
    }
    plan.step();
    for (const Shape::Level& level : s.levels) {
      std::vector<std::vector<Term>> sent(n_lines);
      for (int l : level.eliminated) {
        const Shape::Line& line = s.lines[l];
        for (const auto& [to, block] : {std::pair<int, int>{line.above, line.to_above},
                                        std::pair<int, int>{line.below, line.to_below}})
          if (to >= 0 && line.size)
            sent[to].push_back(
                {block, 1, line.size, at[l], line.size, 0, line_sizes[to], kWork, -1});
      }
      for (int l : level.remaining) plan.operation(at[l], kWork, line_sizes[l], true, sent[l]);
      plan.step();
    }
    int row = 0;
    for (int l : s.root) {
      std::vector<Term> terms;
      int column = 0;
      for (int m : s.root) {
        if (line_sizes[m])
          terms.push_back({s.root_inverse + row + column * s.root_size, s.root_size, 1, at[m],
                           line_sizes[m], 0, line_sizes[l], kWork, 1});
        column += line_sizes[m];
      }
      plan.operation(values + at[l], kWork, line_sizes[l], false, terms);
      row += line_sizes[l];
    }
    plan.step();
    for (auto level = s.levels.rbegin(); level != s.levels.rend(); ++level) {
      for (int l : level->eliminated) {
        const Shape::Line& line = s.lines[l];
        std::vector<Term> terms = {
            {line.inverse, line.size, 1, at[l], line.size, 0, line.size, kWork, 1}};
        for (const auto& [from, block] : {std::pair<int, int>{line.above, line.to_above},
                                          std::pair<int, int>{line.below, line.to_below}})
          if (from >= 0 && line_sizes[from])
            terms.push_back({block, line.size, 1, values + at[from], line_sizes[from], 0,
                             line.size, kWork, -1});
        plan.operation(values + at[l], kWork, line.size, false, terms);
      }
      plan.step();
    }
    for (int l = 0; l < n_lines; l++)
      if (on_port[l].count)
        plan.operation(
            on_port[l].port, kPort, on_port[l].count, !inward,
            {{-1, 0, 0, values + at[l] + on_port[l].first, 0, 0, on_port[l].count, kWork, 1}});
    for (int e = 0; e < n_rows; e++) {
      const RowShape& row = rows[e];
      const int np = row.n_port, lines = row.n_top + row.n_bottom;
      if (!np) continue;
      std::vector<Term> terms;
      if (lines) terms.push_back({s.to_port[e], np, 1, values + at[e], lines, 0, np, kWork, 1});
      if (inward) terms.push_back({s.inverse[e], np, 1, row.port, np, 0, np, kPort, 1});
      if (!inward && row.n_given)
        terms.push_back(
            {s.to_port[e] + lines * np, np, 1, row.given, row.n_given, 0, np, kBefore, 1});
      plan.operation(row.port, kPort, np, !inward, terms);
    }
    if (inward) {
      // The reaction on the face before, whose nodes on the lines two rows share.
      std::vector<int> cuts;
      for (const RowShape& row : rows)
        if (row.n_given) cuts.insert(cuts.end(), {row.given, row.given + row.n_given});
      std::sort(cuts.begin(), cuts.end());
      cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
      for (size_t c = 0; c + 1 < cuts.size(); c++) {
        const int start = cuts[c], size = cuts[c + 1] - start;
        std::vector<Term> terms;
        for (int e = 0; e < n_rows; e++) {
          const RowShape& row = rows[e];
          if (!row.n_given || start < row.given || start >= row.given + row.n_given) continue;
          const int np = row.n_port, lines = row.n_top + row.n_bottom, skip = start - row.given;
          if (lines)
            terms.push_back(
                {s.given[e] + skip * lines, 1, lines, values + at[e], lines, 0, size, kWork, -1});
          if (np)
            terms.push_back(
                {s.to_port[e] + (lines + skip) * np, 1, np, row.port, np, 0, size, kPort, 1});
        }
        plan.operation(start, kBefore, size, true, terms);
      }
    }
    plan.step();
    return std::pair<size_t, int>{first, int(plan.starts.size() - first) - 1};
  };
  const auto in = direction(true), outward = direction(false);
  const Unknown* unknowns = upload(s.unknowns, plan.unknowns);
  const Column* columns = upload(s.columns, plan.columns);
  const int* starts = upload(s.starts, plan.starts);
  s.inward = {unknowns, columns, starts + in.first, in.second};
  s.outward = {unknowns, columns, starts + outward.first, outward.second};
  s.largest_step = plan.largest;
  return out;
}

// ---------------------------------------------------------------------------
// Host: factorisation

struct Problem {
  std::shared_ptr<const Shape> shape;
  std::shared_ptr<const Memory> memory;  // shared by the problems made together
  const Float2* matrices;
};

size_t host_bytes(const Problem& problem) {
  return problem.memory->on_host ? problem.shape->stored * sizeof(Float2) : 0;
}

namespace {

struct ProblemMemory {
  Memory elements, layers, entries, line_entries, temporary, scratch, tasks, made;
};
ProblemMemory& problem_memory() {
  static ProblemMemory* memory = new ProblemMemory;
  return *memory;
}

// Problems [first, last) of the batch, whose rows start at `row`.
void factorise_part(const Batch& batch, int first, int last, int row, int line,
                    const Double2* elements, const Double2* layers, const Entry* entries,
                    const Entry* line_entries, Double2* stored, Double2* temporary) {
  ProblemMemory& memory = problem_memory();
  std::vector<RowTask> rows;
  std::vector<SumTask> sums;
  size_t depth = 0, stride = 1;
  int block = 1, widest = 1;
  std::vector<Double2*> store, hold;
  for (int q = first; q < last; q++) {
    const Shape& s = *batch.shapes[q];
    depth = std::max(depth, s.levels.size());
    store.push_back(stored);
    hold.push_back(temporary);
    const int* maps = static_cast<const int*>(s.maps.data);
    for (size_t e = 0; e < s.rows.size(); e++, row++) {
      const RowShape& shape = s.rows[e];
      const Batch::Row& data = batch.rows[row];
      if (shape.size == 0) continue;
      stride = std::max(stride, size_t(shape.size) * shape.size);
      // An edge touches the next one and, at most, all that is not an edge.
      int others = shape.size, edge = 0;
      for (const auto& e : shape.edges) others -= e[1], edge = std::max(edge, e[1]);
      block = std::max({block, shape.n_port, edge});
      widest = std::max(widest, edge + others);
      rows.push_back({shape.size,
                      int(shape.edges.size()),
                      shape.n_port,
                      shape.n_top,
                      shape.n_bottom,
                      shape.n_given,
                      int(shape.element.size()),
                      int(shape.layers.size()) / (2 * g_layers),
                      maps + s.edges_at[e],
                      maps + s.element_at[e],
                      maps + s.layers_at[e],
                      data.element < 0 ? nullptr : elements + data.element,
                      data.layer < 0 ? nullptr : layers + data.layer,
                      entries + data.first_entry,
                      data.n_entries,
                      stored + s.inverse[e],
                      stored + s.to_port[e],
                      stored + s.given[e],
                      temporary + s.top[e],
                      temporary + s.bottom[e + 1],
                      temporary + s.links[e].matrix});
    }
    for (size_t l = 0; l < s.lines.size(); l++, line++) {
      const int start = batch.first_line_entry[line];
      if (s.lines[l].size)
        sums.push_back({s.lines[l].size, temporary + s.top[l], temporary + s.bottom[l],
                        line_entries + start, batch.first_line_entry[line + 1] - start});
    }
    stored += s.stored;
    temporary += s.temporary;
  }
  size_t apart = 0, shared = workspace<Double2>(block, block + widest);
  if (shared > kSharedSpace) {
    apart = stride, stride += size_t(block) * widest;
    shared = workspace<Double2>(block, block);
  }
  const size_t together = std::max<size_t>(1, kScratch / (stride * sizeof(Double2)));
  Double2* scratch = memory.scratch.reserve<Double2>(std::min(together, rows.size()) * stride);
  for (size_t start = 0; start < rows.size(); start += together) {
    const int count = int(std::min(together, rows.size() - start));
    condense_rows<<<count, kThreads, shared>>>(upload(memory.tasks, rows.data() + start, count),
                                               scratch, stride, block, apart);
    check(cudaGetLastError(), "condensation of the rows");
  }
  if (sums.empty()) return;
  sum_lines<<<int(sums.size()), kThreads>>>(upload(memory.tasks, sums));
  check(cudaGetLastError(), "assembly of the lines");
  for (size_t k = 0; k < depth; k++) {
    std::vector<PivotTask> pivots;
    std::vector<UpdateTask> updates;
    for (int q = first; q < last; q++) {
      const Shape& s = *batch.shapes[q];
      if (k >= s.levels.size()) continue;
      const Shape::Level& level = s.levels[k];
      Double2 *kept = store[q - first], *held = hold[q - first];
      std::vector<UpdateTask> of(s.lines.size(), UpdateTask{});
      for (size_t i = 0; i < level.eliminated.size(); i++) {
        const int l = level.eliminated[i];
        const Shape::Line& line = s.lines[l];
        if (line.size == 0) continue;
        const auto size = [&](int other) { return other < 0 ? 0 : s.lines[other].size; };
        const auto link = [&](int which) {
          return which < 0 ? nullptr : held + s.links[which].matrix;
        };
        const Double2 *above = link(level.link_above[i]), *below = link(level.link_below[i]);
        pivots.push_back({line.size, size(line.above), size(line.below), held + s.top[l], above,
                          below, kept + line.inverse, kept + line.to_above, kept + line.to_below});
        if (line.above >= 0) {
          UpdateTask& update = of[line.above];
          update.n_down = line.size;
          update.down = above, update.down_solved = kept + line.to_above;
          update.next_solved = kept + line.to_below;
        }
        if (line.below >= 0) {
          UpdateTask& update = of[line.below];
          update.n_up = line.size;
          update.up = below, update.up_solved = kept + line.to_below;
        }
      }
      for (size_t i = 0; i < level.remaining.size(); i++) {
        const int l = level.remaining[i];
        UpdateTask& update = of[l];
        update.size = s.lines[l].size;
        update.matrix = held + s.top[l];
        if (level.next[i] >= 0) {
          const Shape::Link& next = s.links[level.next[i]];
          update.n_next = s.lines[next.lower].size;
          update.next = held + next.matrix;
        }
        if (update.size) updates.push_back(update);
      }
    }
    if (!pivots.empty())
      pivot_lines<<<int(pivots.size()), kThreads>>>(upload(memory.tasks, pivots));
    if (!updates.empty())
      update_lines<<<int(updates.size()), kThreads>>>(upload(memory.tasks, updates));
    check(cudaGetLastError(), "elimination of the lines");
  }
  std::vector<BlockTask> blocks;
  std::vector<RootTask> roots;
  for (int q = first; q < last; q++) {
    const Shape& s = *batch.shapes[q];
    const int size = s.root_size;
    if (size == 0) continue;
    Double2 *root = store[q - first] + s.root_inverse, *held = hold[q - first];
    check(cudaMemset(root, 0, size_t(size) * size * sizeof(Double2)), "clearing");
    roots.push_back({size, root});
    for (size_t i = 0, at = 0; i < s.root.size(); i++) {
      const int l = s.root[i], n = s.lines[l].size;
      const size_t next = at + n;
      if (n) blocks.push_back({n, n, size, held + s.top[l], root + at * (size + 1), nullptr});
      if (i + 1 < s.root.size()) {
        const int below = s.lines[s.root[i + 1]].size;
        if (n && below)
          blocks.push_back({n, below, size, held + s.links[s.root_links[i]].matrix,
                            root + at + next * size, root + next + at * size});
      }
      at = next;
    }
  }
  if (roots.empty()) return;
  copy_blocks<<<int(blocks.size()), kThreads>>>(upload(memory.tasks, blocks));
  invert_roots<<<int(roots.size()), kThreads>>>(upload(memory.tasks, roots));
  check(cudaGetLastError(), "inversion of the last lines");
}

}  // namespace

std::vector<std::shared_ptr<const Problem>> factorise(const Batch& batch) {
  ProblemMemory& memory = problem_memory();
  const int count = int(batch.shapes.size());
  std::vector<std::shared_ptr<const Problem>> out;
  if (count == 0) return out;
  const auto view = [](const std::vector<Complex>& v) {
    return reinterpret_cast<const Double2*>(v.data());
  };
  const Double2* elements = upload(memory.elements, view(batch.elements), batch.elements.size());
  const Double2* layers = upload(memory.layers, view(batch.layers), batch.layers.size());
  const Entry* entries = upload(memory.entries, batch.entries);
  const Entry* line_entries = upload(memory.line_entries, batch.line_entries);
  size_t largest = 0;
  for (const auto& shape : batch.shapes) largest = std::max(largest, shape->temporary);
  const int together =
      int(std::max<size_t>(1, kScratch / sizeof(Double2) / std::max<size_t>(1, largest)));
  for (int first = 0, row = 0, line = 0; first < count; first += together) {
    const int last = std::min(count, first + together);
    size_t stored = 0, temporary = 0;
    for (int q = first; q < last; q++) {
      stored += batch.shapes[q]->stored;
      temporary += batch.shapes[q]->temporary;
    }
    Double2* held = memory.temporary.reserve<Double2>(temporary);
    // Zero where no row reaches a line.
    check(cudaMemset(held, 0, temporary * sizeof(Double2)), "clearing");
    size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "size of the memory");
    const size_t bytes = stored * sizeof(Float2);
    auto kept = std::make_shared<Memory>(bytes, free < bytes + kReserve);
    Double2* made = memory.made.reserve<Double2>(stored);
    factorise_part(batch, first, last, row, line, elements, layers, entries, line_entries, made,
                   held);
    const size_t blocks = std::clamp<size_t>(stored / kThreads, 1, kRoundingBlocks);
    round_off<<<int(blocks), kThreads>>>(made, stored, static_cast<Float2*>(kept->data));
    check(cudaDeviceSynchronize(), "rounding of the matrices");
    const Float2* at = static_cast<const Float2*>(kept->data);
    for (int q = first; q < last; q++) {
      const auto& shape = batch.shapes[q];
      out.push_back(std::make_shared<Problem>(Problem{shape, kept, at}));
      at += shape->stored;
      row += int(shape->rows.size());
      line += int(shape->lines.size());
    }
  }
  check(cudaDeviceSynchronize(), "factorisation");
  return out;
}

// ---------------------------------------------------------------------------
// Host: sweep

struct Sweep::Data {
  std::vector<Face> faces;
  Memory maps, inward, outward, work, load, value, host;
  int blocks;
};

Sweep::Sweep(const std::vector<Face>& faces, int n_unknowns) : data_(new Data) {
  Data& d = *data_;
  d.faces = faces;
  std::vector<int> maps;
  int work = 1, largest = 1;
  for (const Face& face : faces) {
    maps.insert(maps.end(), face.port.begin(), face.port.end());
    maps.insert(maps.end(), face.before.begin(), face.before.end());
    work = std::max(work, face.problem->shape->work);
    largest = std::max(largest, face.problem->shape->largest_step);
  }
  const int* at = upload(d.maps, maps);
  std::vector<FaceData> inward, outward;
  for (const Face& face : faces) {
    const Shape& s = *face.problem->shape;
    inward.push_back({s.inward, face.problem->matrices, at, at + face.port.size()});
    outward.push_back({s.outward, face.problem->matrices, at, at + face.port.size()});
    at += face.port.size() + face.before.size();
  }
  std::reverse(inward.begin(), inward.end());
  upload(d.inward, inward);
  upload(d.outward, outward);
  d.work.reserve<Wide>(work);
  d.load.reserve<Wide>(n_unknowns);
  d.value.reserve<Wide>(n_unknowns);
  d.host.reserve<Wide>(n_unknowns, true);
  // The blocks wait for each other: all must fit on the device at once.
  int per_processor = 0, processors = 0;
  check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_processor, sweep_faces, kThreads, 0),
        "occupancy");
  check(cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, 0), "attribute");
  d.blocks = std::min(per_processor * processors, (largest * kLanes + kThreads - 1) / kThreads);
}

Sweep::~Sweep() = default;

namespace {

void launch(const Memory& faces, int count, int blocks, Wide* work, const Wide* load, Wide* value,
            Wide* before) {
  for (int start = 0; start < count; start += kFacesPerLaunch) {
    const FaceData* first = static_cast<const FaceData*>(faces.data) + start;
    int n = std::min(kFacesPerLaunch, count - start);
    void* arguments[] = {&first, &n, &work, &load, &value, &before};
    check(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(sweep_faces), dim3(blocks),
                                      dim3(kThreads), arguments, 0, 0),
          "sweep");
  }
}

void send(Memory& host, const std::vector<Complex>& from, Wide* to) {
  Wide* staged = static_cast<Wide*>(host.data);
  std::transform(from.begin(), from.end(), staged, wide);
  check(cudaMemcpy(to, staged, from.size() * sizeof(Wide), cudaMemcpyHostToDevice), "copy");
}
void fetch(Memory& host, const Wide* from, std::vector<Complex>& to) {
  Wide* staged = static_cast<Wide*>(host.data);
  check(cudaMemcpy(staged, from, to.size() * sizeof(Wide), cudaMemcpyDeviceToHost), "sweep");
  std::transform(staged, staged + to.size(), to.begin(), narrow);
}

}  // namespace

void Sweep::inward(std::vector<Complex>& load, std::vector<Complex>& value) {
  Data& d = *data_;
  Wide *q = static_cast<Wide*>(d.load.data), *y = static_cast<Wide*>(d.value.data);
  send(d.host, load, q);
  check(cudaMemset(y, 0, load.size() * sizeof(Wide)), "clearing");
  launch(d.inward, int(d.faces.size()), d.blocks, static_cast<Wide*>(d.work.data), q, y, q);
  value.resize(load.size());
  fetch(d.host, q, load);
  fetch(d.host, y, value);
}

void Sweep::outward(std::vector<Complex>& value) {
  Data& d = *data_;
  Wide* y = static_cast<Wide*>(d.value.data);
  send(d.host, value, y);
  launch(d.outward, int(d.faces.size()), d.blocks, static_cast<Wide*>(d.work.data), y, y, y);
  fetch(d.host, y, value);
}

}  // namespace star_cuda
