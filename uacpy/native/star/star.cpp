// star - two-way sound propagation in a range-dependent fluid and elastic
// waveguide (Slab Transfer by Algebraic Recursion).
//
// The Helmholtz equation for the pressure in fluids and the Navier equation for
// the displacement in solids are solved in their axisymmetric weak form on
// spectral elements that follow every interface. The mesh is a chain of slabs in
// range, each a column of elements in depth. The unknowns of the global system
// are the fields on the slab faces; GMRES solves it, preconditioned by a sweep
// away from the source and back in which everything beyond a face is replaced by
// a few complex-length layers. A slab costs one block-tridiagonal elimination in
// depth, so the work grows as the depth times the range.
//
// Time convention inside: exp(-i omega t). The field is written conjugated, so
// an outgoing wave leaves the program as exp(-i k r).
//
// Scaling inside: lengths by k0 = omega/1500, speeds by 1500 m/s, densities by
// 1 g/cm3. Within the near zone (faces 0 to n_near) the unknown is
// sqrt(r_near) p and the equations are cylindrical; beyond, it is sqrt(r) p and
// they are Cartesian, so slabs that differ only by their range share matrices.
//
// Behind the source either the axis, through which an echo passes and comes out
// again, or open water: see Beginning.
//
// Input, star.in, a stream of native 4-byte integers (i) and 8-byte reals (d);
// units Hz, m, m/s, g/cm3, dB per wavelength:
//   8 characters 'STAR0002'
//   12 i: order, slabs J, rows E, absorbing rows, media, profiles, slabs of the
//     near zone, floor (0 vacuum, 1 rigid, 2 half-space), sources, receiver
//     ranges, receiver depths, slabs next to the source where an echo is a wave
//     of its own that leaves behind it (0: it passes through the axis)
//   3 d: frequency, residual to reach, memory (GB)
//   J+1 d: ranges of the slab faces, from 0
//   (J+1)(E+1) d: depth of every element edge, edge fastest
//   J E i: what fills each row of each slab: 0 void, 1 rigid, 2 fluid, 3 solid
//   J E i: its medium
//   5 d per medium: density, speed, attenuation, shear speed, its attenuation
//   1 i per medium: its profile, or -1
//   per profile: 2 i, numbers of ranges and depths; the ranges; the depths;
//     (speed, attenuation) at each, depth fastest
//   the source depths; their complex amplitudes; receiver ranges and depths
//
// star_second.in, if there is one, is the same problem on another mesh, turned to
// where the iterations stall on the first.
//
// The loops over slabs are shared between OpenMP threads (OMP_NUM_THREADS); built
// without OpenMP the program runs them in turn, with the same result. Built with
// star_cuda.cu, it leaves the bulk of a large mesh to a CUDA device if there is
// one (see star_cuda.h).
//
// Output, star.out: 5 i, the numbers of receiver depths and ranges, the
// iterations, the sections the range was cut into and whether a CUDA device took
// part; 2 d, the frequency and the largest residual; the complex pressure, range fastest, for a
// source of unit amplitude at 1 m, NaN outside the media.

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "star_cuda.h"

using std::array;
using std::string;
using std::vector;
using Complex = std::complex<double>;
using Matrix = Eigen::Matrix<Complex, Eigen::Dynamic, Eigen::Dynamic>;
using Vector = Eigen::Matrix<Complex, Eigen::Dynamic, 1>;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kReferenceSpeed = 1500.0;
constexpr int kVoid = 0, kRigid = 1, kFluid = 2, kSolid = 3;
constexpr int kFields = 3;  // pressure, radial and vertical displacement

// Outgoing layers: layer j lets a wave of horizontal wavenumber k (in units of
// k0) back with the amplitude ((k_j - k)/(k_j + k))^2 (Guddati's midpoint-
// integrated linear elements of length 2i/k_j). One set for every environment,
// from Zolotarev's problem (Druskin, Guettel and Knizhnerman, SIAM Rev. 58,
// 90-116, 2016): the n constants that return least between a and b are
//   b dn((2 m - 1) K / (2 n)), m = 1 to n, of modulus sqrt(1 - a^2/b^2),
// K the complete elliptic integral. Five of them from 0.07 to 1.05 are for guided
// waves; five from 0.1 to 5, times i, are for evanescent waves.
const vector<Complex> kLayers = {{0.9680, 0}, {0.5680, 0}, {0.2711, 0}, {0.1294, 0}, {0.0759, 0},
                                 {0, 4.3720}, {0, 1.9599}, {0, 0.7071}, {0, 0.2551}, {0, 0.1144}};

constexpr int kBasis = 30;                // GMRES vectors a section leaves room for
constexpr int kKept = kBasis / 2;         // iterations whose swept vectors share that room
constexpr int kTrial = 20;                // iterations before their number is foreseen
constexpr int kPace = 5;                  // on a first mesh: iterations their pace is taken over,
constexpr int kPatience = 30;             // and the most accepted ahead at that pace
constexpr int kOverlap = 12;              // faces two sections of the range share
constexpr int kShortestSection = 128;     // faces
constexpr int kBatch = 128;               // slabs factorised together
constexpr size_t kElementsKept = 4096;    // condensed elements shared between batches
constexpr double kDeviceElements = 2500;  // a smaller mesh is left to the processor
constexpr double kMostGrowth = 100;       // of the entries in an elimination left as it is
constexpr double kResonance = 1e4;        // field inside an element for one on its edges
constexpr double kTraceLoss = 1e-5;       // of the squared wavenumber, where it is more

// Outgoing problems only precondition the iterations, so neighbouring faces share
// one: their row edges differ by less than twice kShared (wavelengths in water),
// their sound speeds by a phase under 8 kSharedPhase over the faces that share.
constexpr double kShared = 0.01, kSharedPhase = 0.02;

// Elements interpolated in range between kNodes condensed ones, to this accuracy
// relative to their largest entry.
constexpr int kNodes = 8;
constexpr double kInterpolation = 1e-8;
constexpr double kStraight = 1e-8;  // of the edges of the rows, times k0

Complex layer_length(int l) { return Complex(0, 2) / kLayers[l % kLayers.size()]; }

[[noreturn]] void fail(const string& message) {
  std::fprintf(stderr, "star error: %s\n", message.c_str());
  std::exit(1);
}

// Attenuation in dB per wavelength as a complex speed.
Complex lossy(double speed, double attenuation) {
  static const double tangent = 1 / (40 * kPi * std::log10(std::exp(1.)));
  return speed / kReferenceSpeed / Complex(1, tangent * attenuation);
}

// ---------------------------------------------------------------------------
// Problem: the deck

struct Profile {
  vector<double> r, z;
  vector<Complex> speed;  // depth fastest

  static void locate(const vector<double>& axis, double t, int& i, double& f) {
    const int n = int(axis.size());
    i = 0, f = 0;
    if (n < 2 || t <= axis[0]) return;
    if (t >= axis[n - 1]) {
      i = n - 2, f = 1;
      return;
    }
    i = int(std::upper_bound(axis.begin(), axis.end(), t) - axis.begin()) - 1;
    f = (t - axis[i]) / (axis[i + 1] - axis[i]);
  }

  Complex at(double range, double depth) const {
    int i, k;
    double f, g;
    locate(r, range, i, f);
    locate(z, depth, k, g);
    const int n = int(z.size()), i2 = r.size() > 1 ? i + 1 : i, k2 = n > 1 ? k + 1 : k;
    return (1 - f) * ((1 - g) * speed[i * n + k] + g * speed[i * n + k2]) +
           f * ((1 - g) * speed[i2 * n + k] + g * speed[i2 * n + k2]);
  }
};

struct Medium {
  double density;
  Complex cp, cs;
  int profile;  // of cp, or -1
};

struct Material {
  double rho;
  Complex mu, lambda, modulus;  // modulus = lambda + 2 mu
};

struct Problem {
  int order, n_slabs, n_rows, n_absorber, n_near, floor;
  int n_open;  // slabs next to the source where an echo is a wave of its own, or 0
  double frequency, tolerance, memory;  // memory in bytes
  vector<double> r, z;                  // faces; element edges on each face
  vector<int> kinds, media_of;
  vector<Medium> media;
  vector<Profile> profiles;
  Vector source;  // load on the nodes of the axis
  vector<double> receiver_r, receiver_z;

  double edge(int face, int l) const { return z[size_t(face) * (n_rows + 1) + l]; }
  int kind(int slab, int row) const {
    return kinds[size_t(std::min(slab, n_slabs - 1)) * n_rows + row];
  }
  int medium(int slab, int row) const {
    return media_of[size_t(std::min(slab, n_slabs - 1)) * n_rows + row];
  }
  bool absorbs(int row) const { return row >= n_rows - n_absorber; }
  // The absorbing layer: depth stretched as z (1 + i) below its top.
  Complex stretch(int row) const { return absorbs(row) ? Complex(1, 1) : Complex(1, 0); }
  double middle(int slab) const {
    const int j = std::min(slab, n_slabs - 1);
    return .5 * (r[j] + r[j + 1]);
  }
  // Medium of a row at a point; the absorbing layer holds the values at its top.
  Material material(int slab, int row, double range, double depth) const {
    const Medium& m = media[medium(slab, row)];
    if (absorbs(row)) depth = edge(std::min(slab, n_slabs), n_rows - n_absorber);
    const Complex cp = m.profile < 0 ? m.cp : profiles[m.profile].at(range, depth);
    Material out;
    out.rho = m.density;
    out.mu = m.density * m.cs * m.cs;
    out.modulus = m.density * cp * cp;
    out.lambda = out.modulus - 2. * out.mu;
    return out;
  }
};

// Gauss-Lobatto-Legendre nodes, weights and differentiation matrix.
struct Reference {
  int n;
  vector<double> x, w;
  Eigen::MatrixXd d;

  explicit Reference(int order) : n(order + 1), x(n), w(n), d(Eigen::MatrixXd::Zero(n, n)) {
    vector<double> top(n);
    for (int i = 0; i < n; i++) {
      double t = -std::cos(kPi * i / order), before = 0, last = 0;
      const auto legendre = [&] {
        before = 1, last = t;
        for (int k = 2; k <= order; k++) {
          const double next = ((2 * k - 1) * t * last - (k - 1) * before) / k;
          before = last, last = next;
        }
      };
      for (int pass = 0; pass < 100; pass++) {
        legendre();
        const double step = (t * last - before) / (n * last);
        t -= step;
        if (std::fabs(step) < 1e-16) break;
      }
      legendre();
      x[i] = t, top[i] = last, w[i] = 2. / (order * n * last * last);
    }
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++)
        if (i != j) d(i, j) = top[i] / (top[j] * (x[i] - x[j]));
    d(0, 0) = -order * n / 4.;
    d(order, order) = order * n / 4.;
  }

  vector<double> lagrange(double t) const {
    vector<double> l(n, 1.);
    for (int a = 0; a < n; a++)
      for (int b = 0; b < n; b++)
        if (b != a) l[a] *= (t - x[b]) / (x[a] - x[b]);
    return l;
  }
};

// ---------------------------------------------------------------------------
// Element matrices. Node (a, b): a along range, b along depth.

class Elements {
 public:
  const Problem& p;
  const Reference ref;
  const int n;
  const double r_near;

  explicit Elements(const Problem& problem)
      : p(problem), ref(problem.order), n(ref.n), r_near(problem.r[problem.n_near]) {}

  int fields(int slab, int row) const { return p.kind(slab, row) == kSolid ? 2 : 1; }

  // The weight of the equations at a range. The echo keeps the one it has where
  // it leaves the cylindrical slabs, so that it does not grow towards the source.
  double weight(int slab, double range, bool cylindrical) const {
    if (!cylindrical) return 1;
    return (slab < p.n_open ? p.r[p.n_open] : range) / r_near;
  }
  static int field(int n_fields, int f) { return n_fields == 1 ? 0 : 1 + f; }

  // Unknowns inside an element and on its edges, numbered (a n + b) fields + f.
  void split(int n_fields, vector<int>& inside, vector<int>& edge) const {
    for (int a = 0; a < n; a++)
      for (int b = 0; b < n; b++)
        for (int f = 0; f < n_fields; f++) {
          const bool in = a > 0 && a < n - 1 && b > 0 && b < n - 1;
          (in ? inside : edge).push_back((a * n + b) * n_fields + f);
        }
  }

  // An element as coefficients on its nodes. With X and Y the derivatives along
  // the two reference axes, fields f and g are coupled by the sum over the nodes of
  //   c[xx] Xf Xg + c[xy] Xf Yg + c[yx] Yf Xg + c[yy] Yf Yg + c[mass] f g.
  using Coupling = star_cuda::Coupling;
  static const vector<Coupling>& couplings(int n_fields) {
    static const vector<Coupling> fluid = {{0, 0, 0, 1, 1, 2, 3}},
                                  solid = {{0, 0, 0, 1, 1, 2, 9},
                                           {1, 1, 3, 4, 4, 5, 9},
                                           {0, 1, -1, 6, 7, 8, -1}};
    return n_fields == 1 ? fluid : solid;
  }
  static int coefficient_count(int n_fields) { return n_fields == 1 ? 4 : 10; }

  // Slope of the lines and stretch in depth at a node of an element.
  struct Node {
    double r, z;
    Complex zx, zy;
  };
  Node node(int slab, int row, int i, int j) const {
    const double r1 = p.r[slab], r2 = p.r[slab + 1];
    const double a0 = p.edge(slab, row), a1 = p.edge(slab, row + 1);
    const double b0 = p.edge(slab + 1, row), b1 = p.edge(slab + 1, row + 1);
    const double t = .5 * (1 + ref.x[i]), u = .5 * (1 + ref.x[j]);
    const Complex s = p.stretch(row);
    return {r1 + (r2 - r1) * t, (a0 * (1 - t) + b0 * t) * (1 - u) + (a1 * (1 - t) + b1 * t) * u,
            s * (.5 * ((b0 - a0) * (1 - u) + (b1 - a1) * u)),
            s * (.5 * ((a1 - a0) * (1 - t) + (b1 - b0) * t))};
  }

  // The coefficients of an element, node (i, j) of each at i n + j.
  void coefficients(int slab, int row, bool cylindrical, Complex* out) const {
    const int nf = fields(slab, row);
    const double half = .5 * (p.r[slab + 1] - p.r[slab]);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++, out++) {
        const Node at = node(slab, row, i, j);
        const Material m = p.material(slab, row, cylindrical ? at.r : p.middle(slab), at.z);
        const Complex w = ref.w[i] * ref.w[j] * half * at.zy * weight(slab, at.r, cylindrical);
        // d/dr = x X + y Y and d/dz = e Y
        const Complex e = 1. / at.zy, x = 1 / half, y = -at.zx * e / half;
        const auto put = [&](int k, Complex value) { out[k * n * n] = w * value; };
        if (nf == 1) {
          put(0, x * x / m.rho);
          put(1, x * y / m.rho);
          put(2, (y * y + e * e) / m.rho);
          put(3, -1. / m.modulus);
          continue;
        }
        put(0, m.modulus * x * x);
        put(1, m.modulus * x * y);
        put(2, m.modulus * y * y + m.mu * e * e);
        put(3, m.mu * x * x);
        put(4, m.mu * x * y);
        put(5, m.modulus * e * e + m.mu * y * y);
        put(6, m.lambda * x * e);
        put(7, m.mu * x * e);
        put(8, (m.lambda + m.mu) * y * e);
        put(9, -m.rho);
      }
  }

  Matrix element(int slab, int row, bool cylindrical) const {
    const int nf = fields(slab, row), size = n * n;
    vector<Complex> values(size_t(coefficient_count(nf)) * size);
    coefficients(slab, row, cylindrical, values.data());
    Matrix k(size * nf, size * nf);
    const auto& d = ref.d;
    for (const Coupling& c : couplings(nf)) {
      const auto of = [&](int which, int i, int j) {
        return which < 0 ? Complex(0) : values[which * size + i * n + j];
      };
      // f at node (a, b), g at node (u, v)
      for (int u = 0; u < n; u++)
        for (int v = 0; v < n; v++)
          for (int a = 0; a < n; a++) {
            const Complex along = of(c.yx, a, v) * d(a, u);
            Complex xx = 0;
            for (int i = 0; i < n && c.xx >= 0; i++) xx += of(c.xx, i, v) * (d(i, a) * d(i, u));
            for (int b = 0; b < n; b++) {
              Complex value = of(c.xy, u, b) * (d(u, a) * d(b, v)) + along * d(v, b);
              if (b == v) value += xx;
              if (a == u) {
                for (int j = 0; j < n; j++) value += of(c.yy, a, j) * (d(j, b) * d(j, v));
                if (b == v) value += of(c.mass, a, b);
              }
              k((a * n + b) * nf + c.f, (u * n + v) * nf + c.g) = value;
            }
          }
    }
    if (nf == 1) return k;
    for (int a = 0; a < size; a++)
      for (int b = 0; b < size; b++) k(2 * b + 1, 2 * a) = k(2 * a, 2 * b + 1);
    if (cylindrical && slab >= p.n_open) add_hoop(slab, row, k);
    return k;
  }

  // Terms of the hoop strain u_r / r in a solid.
  void add_hoop(int slab, int row, Matrix& k) const {
    const double half = .5 * (p.r[slab + 1] - p.r[slab]);
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++) {
        const Node at = node(slab, row, i, j);
        if (at.r <= 0) continue;
        const Material m = p.material(slab, row, at.r, at.z);
        const Complex w = ref.w[i] * ref.w[j] * half * at.zy * (at.r / r_near);
        const int q = 2 * (i * n + j);
        const auto add = [&](int a, Complex value) {
          k(q, a) += w * m.lambda / at.r * value;
          k(a, q) += w * m.lambda / at.r * value;
        };
        for (int b = 0; b < n; b++) {
          add(2 * (i * n + b), -at.zx / at.zy * ref.d(j, b) / half);
          add(2 * (i * n + b) + 1, ref.d(j, b) / at.zy);
          add(2 * (b * n + j), ref.d(i, b) / half);
        }
        k(q, q) += w * m.modulus / (at.r * at.r);
      }
  }

  // An element and its inside in terms of its edges. Between given edges it may
  // resonate at the very frequency of the run, which costs the digits of all that
  // is made from it: it then absorbs a trace of the waves.
  struct Parts {
    vector<int> in, out;
    Matrix k, inward;
  };
  Parts parts(int slab, int row, bool cylindrical) const {
    const int nf = fields(slab, row), size = n * n;
    Parts e;
    split(nf, e.in, e.out);
    e.k = element(slab, row, cylindrical);
    const auto solve = [&] {
      e.inward = -Matrix(e.k(e.in, e.in)).partialPivLu().solve(Matrix(e.k(e.in, e.out)));
    };
    solve();
    if (e.inward.cwiseAbs().maxCoeff() < kResonance) return e;
    vector<Complex> values(size_t(coefficient_count(nf)) * size);
    coefficients(slab, row, cylindrical, values.data());
    const Complex* mass = &values[size_t(couplings(nf)[0].mass) * size];
    for (int q = 0; q < size * nf; q++) e.k(q, q) += Complex(0, kTraceLoss) * mass[q / nf];
    solve();
    return e;
  }

  // The element condensed on its edges.
  Matrix condensed(int slab, int row, bool cylindrical) const {
    const Parts e = parts(slab, row, cylindrical);
    const Matrix s = e.k(e.out, e.out) + Matrix(e.k(e.out, e.in)) * e.inward;
    return .5 * (s + s.transpose());
  }

  // The outgoing layers beyond face `slab`, in the media of slab `slab` frozen
  // in range: along range (a diagonal), across, and the coupling of the two.
  struct Layers {
    Vector rr;
    Matrix zz, x;
  };
  Layers layers(int slab, int row) const {
    const int nf = fields(slab, row), m = n * nf;
    Layers out = {Vector::Zero(m), Matrix::Zero(m, m), Matrix::Zero(m, m)};
    auto& [rr, zz, x] = out;
    const double top = p.edge(slab, row), height = p.edge(slab, row + 1) - top;
    const Complex zy = p.stretch(row) * (.5 * height);
    for (int k = 0; k < n; k++) {
      const Material c = p.material(slab, row, p.middle(slab), top + .5 * (1 + ref.x[k]) * height);
      const Complex weight = ref.w[k] * zy;
      if (nf == 1) {
        rr[k] += weight / c.rho;
        zz(k, k) -= weight / c.modulus;
        for (int a = 0; a < n; a++)
          for (int b = 0; b < n; b++)
            zz(a, b) += weight / c.rho * ref.d(k, a) * ref.d(k, b) / (zy * zy);
        continue;
      }
      rr[2 * k] += weight * c.modulus;
      rr[2 * k + 1] += weight * c.mu;
      zz(2 * k, 2 * k) -= weight * c.rho;
      zz(2 * k + 1, 2 * k + 1) -= weight * c.rho;
      for (int a = 0; a < n; a++) {
        x(2 * k, 2 * a + 1) += weight * c.lambda * ref.d(k, a) / zy;
        x(2 * k + 1, 2 * a) += weight * c.mu * ref.d(k, a) / zy;
        for (int b = 0; b < n; b++) {
          const Complex g = weight * ref.d(k, a) * ref.d(k, b) / (zy * zy);
          zz(2 * a, 2 * b) += c.mu * g;
          zz(2 * a + 1, 2 * b + 1) += c.modulus * g;
        }
      }
    }
    return out;
  }

  // One of them: a linear element of complex length, integrated at its midpoint.
  // Unknowns: side (near, far), node, field.
  static Matrix layer(const Layers& all, Complex length) {
    const Eigen::Index m = all.rr.size();
    const Matrix xt = all.x.transpose(), mean = length / 4. * all.zz;
    const Matrix stiff = Matrix(all.rr.asDiagonal()) / length;
    Matrix out(2 * m, 2 * m);
    out << stiff + mean - .5 * (all.x + xt), mean - stiff - .5 * (all.x - xt),
        mean - stiff + .5 * (all.x - xt), stiff + mean + .5 * (all.x + xt);
    return out;
  }

  // The layers behind the first face of slab `slab`: the range runs the other way.
  Layers layers_behind(int slab, int row, bool cylindrical) const {
    Layers out = layers(slab, row);
    const double w = weight(slab, p.r[slab], cylindrical);
    out.rr *= w, out.zz *= w, out.x *= -w;
    return out;
  }

  // What the change of unknown to sqrt(r) p leaves on a face, times r, for the
  // medium of `slab`: a diagonal over (node, field).
  vector<array<Complex, kFields>> half_mass(int slab, int face, int row) const {
    vector<array<Complex, kFields>> out(n, {Complex(0), Complex(0), Complex(0)});
    const int kind = p.kind(slab, row);
    if (kind < kFluid) return out;
    const double top = p.edge(face, row), height = p.edge(face, row + 1) - top;
    for (int k = 0; k < n; k++) {
      const Material m = p.material(slab, row, p.middle(slab), top + .5 * (1 + ref.x[k]) * height);
      const Complex ds = ref.w[k] * p.stretch(row) * (.5 * height);
      if (kind == kFluid) {
        out[k][0] = .5 * ds / m.rho;
      } else {
        out[k][1] = ds * (.5 * m.modulus - m.lambda);
        out[k][2] = .5 * ds * m.mu;
      }
    }
    return out;
  }
};

// ---------------------------------------------------------------------------
// Local problems: a few slabs, with or without outgoing layers behind them,
// whose field is wanted for given values on their outer faces and a given load.

struct Spec {
  int first, last;   // slabs [first, last)
  bool left, right;  // the outer face values are given
  int closure;       // times the set of outgoing layers is used
  int port;          // face whose load is given and value wanted, or -1
  bool cylindrical;
  bool open = false;  // outgoing layers behind the first face, no value given there
};

// A column of nodes holds vertical edges (a face or the end of a layer) or only
// crosses the horizontal lines between the rows.
enum class Column { kEdge, kLines, kPort, kLeft, kRight };

struct RowLayout {
  int n_eliminated, n_port, n_top, n_bottom, n_given, size;
  vector<int> position;               // of (column, node, field), or -1
  vector<array<int, 2>> edge_blocks;  // unknowns of each eliminated edge
  vector<int> port, given;            // where the row's values come from
};

struct Layout {
  int n_columns, n_port = 0, n_left = 0, n_right = 0;
  vector<Column> columns;
  vector<int> line_start;                  // first unknown of each line
  vector<int> on_line;                     // number of (line, column, field)
  vector<int> on_port, on_left, on_right;  // number of (node of the face, field)
  vector<RowLayout> rows;
  int line_size(int l) const { return line_start[l + 1] - line_start[l]; }
};

// The outgoing problems only precondition the iterations: single precision.
using Single = std::complex<float>;
template <class T>
using MatrixOf = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;

// y += sign a x, in double precision whatever a is stored in. The products are
// written out: std::complex would test each for infinities.
template <class Block, class X, class Y>
void add_product(double sign, const Block& a, const X& x, Y&& y) {
  Complex* out = y.data();
  for (Eigen::Index c = 0; c < a.cols(); c++) {
    const auto* column = &a.coeffRef(0, c);
    const double re = sign * x[c].real(), im = sign * x[c].imag();
    for (Eigen::Index r = 0; r < a.rows(); r++) {
      const double ar = column[r].real(), ai = column[r].imag();
      out[r] += Complex(ar * re - ai * im, ar * im + ai * re);
    }
  }
}
// y += sign a^T x
template <class Block, class X, class Y>
void add_transposed(double sign, const Block& a, const X& x, Y&& y) {
  for (Eigen::Index c = 0; c < a.cols(); c++) {
    const auto* column = &a.coeffRef(0, c);
    double re = 0, im = 0;
#pragma omp simd reduction(+ : re, im)
    for (Eigen::Index r = 0; r < a.rows(); r++) {
      const double ar = column[r].real(), ai = column[r].imag();
      re += ar * x[r].real() - ai * x[r].imag();
      im += ar * x[r].imag() + ai * x[r].real();
    }
    y[c] += sign * Complex(re, im);
  }
}

template <class T>
struct Local {
  using Value = T;
  std::shared_ptr<const Layout> layout;
  vector<std::shared_ptr<const MatrixOf<T>>> rows;  // condensed rows
  vector<MatrixOf<T>> pivots;                       // inverse pivot of each line
  size_t bytes = 0;
  bool refined = false;  // whether rounding calls for a correction of the lines
};

string key_of(const vector<int64_t>& values) {
  return string(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(int64_t));
}
int64_t rounded(double value) { return std::llround(value * 1e9); }

class LocalSolver {
 public:
  const Problem& p;
  const Elements el;
  const int order, n, n_rows, n_slabs, n_near;
  const bool on_device;  // whether a CUDA device takes its part
  size_t bytes = 0;      // of host memory

  LocalSolver(const Problem& problem, bool may_use_device)
      : p(problem),
        el(problem),
        order(problem.order),
        n(order + 1),
        n_rows(problem.n_rows),
        n_slabs(problem.n_slabs),
        n_near(problem.n_near),
        on_device(may_use_device && double(problem.n_slabs) * problem.n_rows >= kDeviceElements &&
                  open_device()) {}

  int face_nodes() const { return n_rows * order + 1; }

  // Factorise the local problems, sharing whatever two of them have in common.
  template <class T>
  vector<std::shared_ptr<const Local<T>>> build(const vector<Spec>& specs) {
    // Named one by one: clang captures no structured binding in a parallel loop.
    auto& cache = std::get<Cache<T>>(caches_);
    auto& rows = cache.rows;
    auto& locals = cache.locals;
    const Plan plan = planned(specs, rows, locals);
    fill(rows, plan.rows, [&](const RowTask& t) {
      return condensed_row<T>(specs[t.problem], *plan.layouts[t.problem], t.row);
    });
    for (const RowTask& t : plan.rows) bytes += rows.at(t.key)->size() * sizeof(T);
    vector<std::shared_ptr<Local<T>>> made(plan.problems.size());
    // One problem alone, the near zone, leaves the threads to its matrices.
#pragma omp parallel for schedule(dynamic) if (made.size() > 1)
    for (int i = 0; i < int(made.size()); i++) {
      const int q = plan.problems[i];
      made[i] = std::make_shared<Local<T>>();
      made[i]->layout = plan.layouts[q];
      for (int e = 0; e < n_rows; e++) made[i]->rows.push_back(rows.at(plan.row_ids[q][e]));
      factorise(specs[q], *made[i]);
    }
    for (size_t i = 0; i < made.size(); i++) {
      locals[plan.keys[plan.problems[i]]] = made[i];
      bytes += made[i]->bytes;
    }
    vector<std::shared_ptr<const Local<T>>> out;
    for (const string& key : plan.keys) out.push_back(locals.at(key));
    return out;
  }

  // The same on the device, for outgoing problems of one slab.
  vector<std::shared_ptr<const star_cuda::Problem>> build_on_device(const vector<Spec>& specs) {
    const std::unordered_map<int64_t, std::shared_ptr<const Matrix>> no_rows;
    const Plan plan = planned(specs, no_rows, device_problems_);
    const int count = int(plan.problems.size());
    star_cuda::Batch& batch = batch_;
    batch.rows.assign(size_t(count) * n_rows, {});
    batch.entries.clear(), batch.line_entries.clear();
    batch.shapes.clear(), batch.first_line_entry.clear();
    std::unordered_map<const Matrix*, long> placed;
    vector<const Matrix*> elements;
    long element_size = 0, layer_size = 0;
    for (int i = 0; i < count; i++) {
      const Spec& s = specs[plan.problems[i]];
      const Layout& t = *plan.layouts[plan.problems[i]];
      batch.shapes.push_back(shape(s, plan.layouts[plan.problems[i]]));
      for (int e = 0; e < n_rows; e++) {
        auto& row = batch.rows[size_t(i) * n_rows + e];
        if (p.kind(s.first, e) >= kFluid) {
          const Matrix* m = elements_.at(element_key(s.first, e, false)).get();
          const auto [it, fresh] = placed.emplace(m, element_size);
          if (fresh) elements.push_back(m), element_size += m->size();
          row.element = it->second;
        }
        if (p.kind(s.last, e) >= kFluid) {
          const int m = n * el.fields(s.last, e);
          row.layer = layer_size;
          layer_size += m + (m > n ? 2 : 1) * m * m;
        }
        row.first_entry = int(batch.entries.size());
        face_terms(
            s, s.last, e,
            [&](int b, int f) { return t.rows[e].position[(order * n + b) * kFields + f]; },
            [&](int a, int b, Complex v) { batch.entries.push_back({v, a, b}); });
        row.n_entries = int(batch.entries.size()) - row.first_entry;
      }
      for (int l = 0; l <= n_rows; l++) {
        batch.first_line_entry.push_back(int(batch.line_entries.size()));
        line_terms(s, t, l,
                   [&](int a, int b, Complex v) { batch.line_entries.push_back({v, a, b}); });
      }
    }
    batch.first_line_entry.push_back(int(batch.line_entries.size()));
    batch.elements.resize(element_size);
    batch.layers.resize(layer_size);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < int(elements.size()); i++)
      std::copy_n(elements[i]->data(), elements[i]->size(),
                  &batch.elements[placed.at(elements[i])]);
#pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < count * n_rows; i++) {
      if (batch.rows[i].layer < 0) continue;
      const auto layers = el.layers(specs[plan.problems[i / n_rows]].last, i % n_rows);
      const Eigen::Index m = layers.rr.size();
      Complex* out = &batch.layers[batch.rows[i].layer];
      Eigen::Map<Vector>(out, m) = layers.rr;
      Eigen::Map<Matrix>(out + m, m, m) = layers.zz;
      if (m > n) Eigen::Map<Matrix>(out + m + m * m, m, m) = layers.x;
    }
    const auto made = star_cuda::factorise(batch);
    for (int i = 0; i < count; i++) {
      device_problems_[plan.keys[plan.problems[i]]] = made[i];
      bytes += star_cuda::host_bytes(*made[i]);
    }
    vector<std::shared_ptr<const star_cuda::Problem>> out;
    for (const string& key : plan.keys) out.push_back(device_problems_.at(key));
    return out;
  }

  // Forget what no local problem in use refers to, and the names of rows not held.
  void prune() {
    auto& in_double = std::get<Cache<Complex>>(caches_);
    auto& in_single = std::get<Cache<Single>>(caches_);
    prune(in_double);
    prune(in_single);
    for (auto it = row_numbers_.begin(); it != row_numbers_.end();) {
      if (in_double.rows.count(it->second) || in_single.rows.count(it->second))
        ++it;
      else
        it = row_numbers_.erase(it);
    }
    for (auto it = device_problems_.begin(); it != device_problems_.end();) {
      if (it->second.use_count() > 1) {
        ++it;
        continue;
      }
      bytes -= star_cuda::host_bytes(*it->second);
      it = device_problems_.erase(it);
    }
  }

  // Forget the elements once there are many: later slabs may share a few.
  void trim() {
    if (elements_.size() > kElementsKept) elements_.clear();
  }

  // The field of a local problem. `given`: values on the left then the right
  // face; `load`: on the port (either may be null). `reaction`: what the problem
  // exerts on the given faces; `lines`: the field on the lines between the rows.
  template <class T>
  void solve(const Spec& s, const Local<T>& local, const Vector* given, const Vector* load,
             Vector* port, Vector* reaction, vector<Vector>* lines = nullptr) const {
    const Layout& t = *local.layout;
    vector<Vector> g(n_rows + 1);
    for (int l = 0; l <= n_rows; l++) g[l] = Vector::Zero(t.line_size(l));
    const int port_column =
        int(std::find(t.columns.begin(), t.columns.end(), Column::kPort) - t.columns.begin());
    const auto on_port = [&](const auto& visit) {  // the port's nodes on the lines
      for (int l = 0; l <= n_rows; l++)
        for (int f = 0; f < kFields; f++) {
          const int q = t.on_port[l * order * kFields + f];
          if (q >= 0) visit(q, l, t.on_line[(l * t.n_columns + port_column) * kFields + f]);
        }
    };
    if (load) on_port([&](int q, int l, int k) { g[l][k] += (*load)[q]; });
    vector<Vector> row_given(n_rows), row_load(n_rows);
    for (int e = 0; e < n_rows; e++) {
      const RowLayout& row = t.rows[e];
      const MatrixOf<T>& a = *local.rows[e];
      const int lines_size = row.n_top + row.n_bottom;
      Vector y = Vector::Zero(lines_size);
      if (given && row.n_given) {
        row_given[e] = (*given)(row.given);
        add_product(-1, a.block(row.n_port, row.n_port + lines_size, lines_size, row.n_given),
                    row_given[e], y);
      }
      if (load && row.n_port) {
        row_load[e] = (*load)(row.port);
        add_product(1, a.block(row.n_port, 0, lines_size, row.n_port), row_load[e], y);
      }
      g[e] += y.head(row.n_top);
      g[e + 1] += y.tail(row.n_bottom);
    }
    if (local.refined) {
      const vector<Vector> loads = g;
      solve_lines(t, local, g);
      vector<Vector> rest = lines_residual(s, t, local, g, loads);
      solve_lines(t, local, rest);
      for (int l = 0; l <= n_rows; l++) g[l] += rest[l];
    } else {
      solve_lines(t, local, g);
    }
    if (port) {
      port->setZero(t.n_port);
      on_port([&](int q, int l, int k) { (*port)[q] = g[l][k]; });
    }
    if (reaction) reaction->setZero(t.n_left + t.n_right);
    for (int e = 0; e < n_rows; e++) {
      const RowLayout& row = t.rows[e];
      const MatrixOf<T>& a = *local.rows[e];
      const int known = row.size - row.n_eliminated - row.n_port;
      Vector x = Vector::Zero(known);
      x.head(row.n_top) = g[e];
      x.segment(row.n_top, row.n_bottom) = g[e + 1];
      if (row_given[e].size()) x.tail(row.n_given) = row_given[e];
      if (port && row.n_port) {
        Vector y = Vector::Zero(row.n_port);
        add_product(1, a.block(0, row.n_port, row.n_port, known), x, y);
        if (load) add_product(1, a.topLeftCorner(row.n_port, row.n_port), row_load[e], y);
        (*port)(row.port) = y;
      }
      if (reaction && row.n_given) {
        const int start = row.n_port + row.n_top + row.n_bottom;
        Vector y = Vector::Zero(row.n_given);
        add_product(1, a.block(start, row.n_port, row.n_given, known), x, y);
        if (load && row.n_port)
          add_product(-1, a.block(start, 0, row.n_given, row.n_port), row_load[e], y);
        for (int i = 0; i < row.n_given; i++) (*reaction)[row.given[i]] += y[i];
      }
    }
    if (reaction && given) {
      const auto number = [&](int l, int column, int f) {
        const size_t node = size_t(l) * order * kFields + f;
        if (t.columns[column] == Column::kLeft) return t.on_left[node];
        if (t.columns[column] != Column::kRight || t.on_right[node] < 0) return -1;
        return t.n_left + t.on_right[node];
      };
      for (int l = 1; l < n_rows; l++)
        traction(s, l, [&](int c, int d, int f, Complex v) {
          const int a = number(l, c, 0), u = number(l, d, f);
          if (a < 0 || u < 0) return;
          (*reaction)[a] += v * (*given)[u];
          (*reaction)[u] += v * (*given)[a];
        });
    }
    if (lines) *lines = std::move(g);
  }

  // The lines from the loads on them, in place.
  template <class T>
  void solve_lines(const Layout& t, const Local<T>& local, vector<Vector>& g) const {
    const auto times_pivot = [&](int l) {
      Vector x = Vector::Zero(g[l].size());
      add_product(1, local.pivots[l], g[l], x);
      return x;
    };
    for (int e = 0; e < n_rows; e++)
      if (g[e].size() && g[e + 1].size())
        add_transposed(-1, coupling(t, local, e), times_pivot(e), g[e + 1]);
    for (int l = n_rows; l >= 0; l--) {
      if (!g[l].size()) continue;
      if (l < n_rows && g[l + 1].size()) add_product(-1, coupling(t, local, l), g[l + 1], g[l]);
      g[l] = times_pivot(l);
    }
  }

  // What the field `g` on the lines leaves of the loads on them.
  template <class T>
  vector<Vector> lines_residual(const Spec& s, const Layout& t, const Local<T>& local,
                                const vector<Vector>& g, vector<Vector> loads) const {
    for (int l = 0; l <= n_rows; l++) {
      if (!g[l].size()) continue;
      if (l < n_rows) {
        const RowLayout& row = t.rows[l];
        add_product(-1, local.rows[l]->block(row.n_port, row.n_port, row.n_top, row.n_top), g[l],
                    loads[l]);
        if (g[l + 1].size()) add_product(-1, coupling(t, local, l), g[l + 1], loads[l]);
      }
      if (l > 0) {
        const RowLayout& row = t.rows[l - 1];
        const int start = row.n_port + row.n_top;
        add_product(-1, local.rows[l - 1]->block(start, start, row.n_bottom, row.n_bottom), g[l],
                    loads[l]);
        if (g[l - 1].size()) add_transposed(-1, coupling(t, local, l - 1), g[l - 1], loads[l]);
      }
      line_terms(s, t, l, [&](int i, int k, Complex v) {
        loads[l][i] -= v * g[l][k];
        loads[l][k] -= v * g[l][i];
      });
    }
    return loads;
  }

  // Field on every node of a row of the problem from its lines, port and given
  // values: the edges eliminated in condensed_row are recovered here.
  Vector row_field(const Spec& s, const Layout& t, int e, const vector<Vector>& lines,
                   const Vector& port, const Vector& given) const {
    const RowLayout& row = t.rows[e];
    Vector x(row.size);
    x.segment(row.n_eliminated, row.n_port) = port(row.port);
    const int start = row.n_eliminated + row.n_port;
    x.segment(start, row.n_top) = lines[e];
    x.segment(start + row.n_top, row.n_bottom) = lines[e + 1];
    x.tail(row.n_given) = given(row.given);
    if (row.n_eliminated) {
      const Matrix m = assembled_row(s, t, e);
      const int rest = row.size - row.n_eliminated;
      x.head(row.n_eliminated) =
          -Matrix(m.topLeftCorner(row.n_eliminated, row.n_eliminated))
               .partialPivLu()
               .solve(m.topRightCorner(row.n_eliminated, rest) * x.tail(rest));
    }
    return x;
  }

 private:
  std::unordered_map<string, std::shared_ptr<const Matrix>> elements_;
  std::unordered_map<string, int64_t> row_numbers_;  // of the distinct rows held
  int64_t next_row_ = 0;                             // never given twice
  template <class T>
  struct Cache {
    std::unordered_map<int64_t, std::shared_ptr<const MatrixOf<T>>> rows;
    std::unordered_map<string, std::shared_ptr<const Local<T>>> locals;
  };
  std::tuple<Cache<Complex>, Cache<Single>> caches_;
  std::unordered_map<string, std::shared_ptr<const Layout>> layouts_;

  std::unordered_map<string, std::shared_ptr<const star_cuda::Problem>> device_problems_;
  std::unordered_map<const Layout*, std::shared_ptr<const star_cuda::Shape>> shapes_;
  star_cuda::Batch batch_;

  bool open_device() const {
    vector<double> d;
    for (int i = 0; i < n; i++)
      for (int j = 0; j < n; j++) d.push_back(el.ref.d(i, j));
    vector<Complex> lengths;
    for (int l = 0; l < int(kLayers.size()); l++) lengths.push_back(layer_length(l));
    return star_cuda::open(n, d.data(), lengths);
  }

  // What is to be made for some local problems, their elements being ready.
  struct RowTask {
    int64_t key;
    int problem, row;
  };
  struct Plan {
    vector<std::shared_ptr<const Layout>> layouts;
    vector<vector<int64_t>> row_ids;
    vector<string> keys;
    vector<int> problems;  // which of them are new
    vector<RowTask> rows;
  };
  struct ElementTask {
    string key;
    int slab, row;
    bool cylindrical;
  };

  template <class Rows, class Locals>
  Plan planned(const vector<Spec>& specs, const Rows& rows, const Locals& locals) {
    const int count = int(specs.size());
    Plan plan;
    for (const Spec& s : specs) plan.layouts.push_back(layout(s));
    vector<vector<string>> row_names(count);
#pragma omp parallel for schedule(dynamic, 8)
    for (int q = 0; q < count; q++)
      for (int e = 0; e < n_rows; e++)
        row_names[q].push_back(row_key(specs[q], plan.layouts[q].get(), e));
    plan.row_ids.resize(count);
    for (int q = 0; q < count; q++) {
      for (const string& name : row_names[q]) {
        const auto [it, fresh] = row_numbers_.emplace(name, next_row_);
        next_row_ += fresh;
        plan.row_ids[q].push_back(it->second);
      }
      plan.keys.push_back(key_of(plan.row_ids[q]) + line_key(specs[q]));
    }
    vector<ElementTask> elements;
    std::unordered_set<string> known;
    std::unordered_set<int64_t> known_rows;
    for (int q = 0; q < count; q++) {
      if (locals.count(plan.keys[q]) || !known.insert(plan.keys[q]).second) continue;
      plan.problems.push_back(q);
      for (int e = 0; e < n_rows; e++) {
        const int64_t id = plan.row_ids[q][e];
        if (rows.count(id) || !known_rows.insert(id).second) continue;
        plan.rows.push_back({id, q, e});
        for (int j = specs[q].first; j < specs[q].last; j++) {
          if (p.kind(j, e) < kFluid) continue;
          const string key = element_key(j, e, specs[q].cylindrical);
          if (!elements_.count(key) && known.insert(key).second)
            elements.push_back({key, j, e, specs[q].cylindrical});
        }
      }
    }
    condense(elements);
    return plan;
  }

  // The elements of a row change smoothly along a straight stretch of the range.
  // A few are condensed and those between them interpolated, where that agrees
  // with others condensed for the check; else the stretch is halved. Returns the
  // elements still to be condensed.
  vector<ElementTask> interpolate(const vector<ElementTask>& tasks) {
    vector<ElementTask> left;
    std::map<int, vector<ElementTask>> by_row;
    for (const ElementTask& t : tasks) (t.cylindrical ? left : by_row[t.row]).push_back(t);
    struct Stretch {
      const vector<ElementTask>* row;
      int from, to;
    };
    vector<Stretch> stretches;
    for (auto& [row, list] : by_row) {
      std::sort(list.begin(), list.end(),
                [](const ElementTask& a, const ElementTask& b) { return a.slab < b.slab; });
      for (int a = 0, b; a < int(list.size()); a = b) {
        b = straight_until(list, a);
        stretches.push_back({&list, a, b});
      }
    }
    using Made = std::pair<const ElementTask*, std::shared_ptr<const Matrix>>;  // null: not made
    vector<vector<Made>> made(stretches.size());
#pragma omp parallel for schedule(dynamic, 1)
    for (int q = 0; q < int(stretches.size()); q++)
      made[q] = along<Made>(*stretches[q].row, stretches[q].from, stretches[q].to);
    for (const auto& some : made)
      for (const auto& [task, matrix] : some) {
        if (matrix)
          elements_[task->key] = matrix;
        else
          left.push_back(*task);
      }
    return left;
  }

  // End of the elements from `a` on that hold one medium between straight lines,
  // on one interval of its sound-speed profile in range.
  int straight_until(const vector<ElementTask>& row, int a) const {
    const auto shape = [&](const ElementTask& t) {
      const int j = t.slab, e = t.row;
      return array<double, 5>{p.r[j + 1] - p.r[j], p.edge(j, e), p.edge(j, e + 1),
                              p.edge(j + 1, e), p.edge(j + 1, e + 1)};
    };
    const ElementTask& first = row[a];
    const auto start = shape(first);
    const int profile = p.media[p.medium(first.slab, first.row)].profile;
    const auto interval = [&](int slab) {
      if (profile < 0) return std::ptrdiff_t(0);
      const vector<double>& nodes = p.profiles[profile].r;
      return std::upper_bound(nodes.begin(), nodes.end(), p.middle(slab)) - nodes.begin();
    };
    array<double, 5> slope{};
    int b = a + 1;
    for (; b < int(row.size()); b++) {
      const int j = row[b].slab;
      if (p.kind(j, first.row) != p.kind(first.slab, first.row) ||
          p.medium(j, first.row) != p.medium(first.slab, first.row) ||
          interval(j) != interval(first.slab))
        break;
      const auto here = shape(row[b]);
      const double distance = j - first.slab;
      bool straight = true;
      for (size_t i = 0; i < here.size(); i++) {
        if (b == a + 1) slope[i] = (here[i] - start[i]) / distance;
        straight &= std::fabs(start[i] + distance * slope[i] - here[i]) < kStraight;
      }
      if (!straight) break;
    }
    return b;
  }

  // The elements [from, to) of a straight stretch, with their matrices if made.
  template <class Made>
  vector<Made> along(const vector<ElementTask>& row, int from, int to) const {
    std::unordered_map<int, std::shared_ptr<const Matrix>> condensed;
    const auto at = [&](int i) -> const Matrix& {
      auto& m = condensed[i];
      if (!m) m = std::make_shared<const Matrix>(el.condensed(row[i].slab, row[i].row, false));
      return *m;
    };
    vector<Made> out;
    vector<array<int, 2>> pending = {{from, to}};
    while (!pending.empty()) {
      const int a = pending.back()[0], b = pending.back()[1];
      pending.pop_back();
      const int count = b - a;
      if (count < 2 * kNodes + 4) {
        for (int i = a; i < b; i++)
          out.push_back({&row[i], condensed.count(i) ? condensed.at(i) : nullptr});
        continue;
      }
      array<int, kNodes> nodes;
      for (int k = 0; k < kNodes; k++)
        nodes[k] = a + int(std::lround(.5 * (count - 1) * (1 - std::cos(kPi * k / (kNodes - 1)))));
      const auto between = [&](int i) {
        Matrix m = Matrix::Zero(at(a).rows(), at(a).cols());
        for (int k = 0; k < kNodes; k++) {
          double weight = 1;
          for (int l = 0; l < kNodes; l++)
            if (l != k)
              weight *= double(row[i].slab - row[nodes[l]].slab) /
                        (row[nodes[k]].slab - row[nodes[l]].slab);
          m.noalias() += weight * at(nodes[k]);
        }
        return m;
      };
      const auto agrees = [&](int k) {
        const int i = (nodes[k] + nodes[k + 1]) / 2;
        const Matrix& exact = at(i);
        return (between(i) - exact).cwiseAbs().maxCoeff() <=
               kInterpolation * exact.cwiseAbs().maxCoeff();
      };
      if (!agrees(kNodes / 2 - 1) || !agrees(0)) {
        pending.push_back({a, a + count / 2});
        pending.push_back({a + count / 2, b});
        continue;
      }
      for (int i = a; i < b; i++)
        out.push_back({&row[i], condensed.count(i) ? condensed.at(i)
                                                   : std::make_shared<const Matrix>(between(i))});
    }
    return out;
  }

  void condense(const vector<ElementTask>& all) {
    const vector<ElementTask> tasks = interpolate(all);
    vector<ElementTask> here, on[2];  // of one field, of two
    for (const ElementTask& t : tasks)
      (on_device && !t.cylindrical ? on[el.fields(t.slab, t.row) - 1] : here).push_back(t);
    for (int nf = 1; nf <= 2; nf++) condense_on_device(on[nf - 1], nf, here);
    fill(elements_, here,
         [&](const ElementTask& t) { return el.condensed(t.slab, t.row, t.cylindrical); });
  }

  // Those that need pivoting across their lines are added to `left`.
  void condense_on_device(const vector<ElementTask>& tasks, int nf, vector<ElementTask>& left) {
    if (tasks.empty()) return;
    const int most = star_cuda::capacity(nf), edge = 4 * order * nf;
    const size_t values = size_t(Elements::coefficient_count(nf)) * n * n;
    for (int start = 0; start < int(tasks.size()); start += most) {
      const int count = std::min(most, int(tasks.size()) - start);
      Complex* input = star_cuda::input(nf, count);
#pragma omp parallel for schedule(static)
      for (int i = 0; i < count; i++)
        el.coefficients(tasks[start + i].slab, tasks[start + i].row, false, input + i * values);
      const auto done = star_cuda::condense(nf, count, Elements::couplings(nf));
      vector<std::shared_ptr<const Matrix>> made(count);
#pragma omp parallel for schedule(static)
      for (int i = 0; i < count; i++)
        if (done.growth[i] < kMostGrowth)
          made[i] = std::make_shared<const Matrix>(
              Eigen::Map<const Matrix>(done.matrix + size_t(i) * edge * edge, edge, edge));
      for (int i = 0; i < count; i++) {
        if (made[i])
          elements_[tasks[start + i].key] = made[i];
        else
          left.push_back(tasks[start + i]);
      }
    }
  }

  std::shared_ptr<const star_cuda::Shape> shape(const Spec& s,
                                                const std::shared_ptr<const Layout>& layout) {
    auto& slot = shapes_[layout.get()];
    if (slot) return slot;
    const Layout& t = *layout;
    vector<star_cuda::RowShape> rows(n_rows);
    for (int e = 0; e < n_rows; e++) {
      const RowLayout& from = t.rows[e];
      star_cuda::RowShape& row = rows[e];
      row.size = from.size, row.n_port = from.n_port, row.n_given = from.n_given;
      row.n_top = from.n_top, row.n_bottom = from.n_bottom;
      row.edges = from.edge_blocks;
      if (from.n_port) row.port = from.port[0];
      if (from.n_given) row.given = from.given[0];
      if (p.kind(s.first, e) >= kFluid) {
        vector<int> inside;
        el.split(el.fields(s.first, e), inside, row.element);
        for (int& q : row.element) q = position(t, e, 0, el.fields(s.first, e), q);
      }
      if (p.kind(s.last, e) >= kFluid) {
        const int nf = el.fields(s.last, e);
        for (int l = 0; l < int(kLayers.size()); l++)
          for (int q = 0; q < 2 * n * nf; q++)
            row.layers.push_back(position(t, e, order + l, nf, q));
      }
    }
    vector<int> sizes;
    vector<star_cuda::OnPort> on_port(n_rows + 1);
    const int c =
        int(std::find(t.columns.begin(), t.columns.end(), Column::kPort) - t.columns.begin());
    for (int l = 0; l <= n_rows; l++) {
      sizes.push_back(t.line_size(l));
      for (int f = kFields - 1; f >= 0; f--) {
        const int q = t.on_port[l * order * kFields + f];
        if (q < 0) continue;
        on_port[l].first = t.on_line[(l * t.n_columns + c) * kFields + f];
        on_port[l].port = q;
        on_port[l].count++;
      }
    }
    return slot = star_cuda::make_shape(rows, sizes, on_port);
  }

  template <class T>
  void prune(Cache<T>& cache) {
    for (auto it = cache.locals.begin(); it != cache.locals.end();) {
      if (it->second.use_count() > 1) {
        ++it;
        continue;
      }
      bytes -= it->second->bytes;
      it = cache.locals.erase(it);
    }
    for (auto it = cache.rows.begin(); it != cache.rows.end();) {
      if (it->second.use_count() > 1) {
        ++it;
        continue;
      }
      bytes -= it->second->size() * sizeof(T);
      it = cache.rows.erase(it);
    }
  }

  template <class Map, class Tasks, class Make>
  void fill(Map& cache, const Tasks& tasks, const Make& make) {
    using Made = std::remove_const_t<typename Map::mapped_type::element_type>;
    vector<std::shared_ptr<const Made>> made(tasks.size());
#pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < int(tasks.size()); i++)
      made[i] = std::make_shared<const Made>(make(tasks[i]));
    for (size_t i = 0; i < tasks.size(); i++) cache[tasks[i].key] = made[i];
  }

  // ---- what makes two matrices equal

  string element_key(int slab, int row, bool cylindrical) const {
    const int m = p.medium(slab, row), profile = p.media[m].profile;
    const bool by_range = profile >= 0 && p.profiles[profile].r.size() > 1;
    const double top = p.edge(slab, row);
    return key_of({m, p.absorbs(row), cylindrical, rounded(p.r[slab + 1] - p.r[slab]),
                   rounded(p.edge(slab, row + 1) - top), rounded(p.edge(slab + 1, row) - top),
                   rounded(p.edge(slab + 1, row + 1) - top),
                   cylindrical || by_range ? rounded(p.r[slab]) : -1,
                   profile >= 0 ? rounded(top) : 0});
  }

  bool medium_changes(int face, int row) const {
    return p.kind(face - 1, row) != p.kind(face, row) ||
           p.medium(face - 1, row) != p.medium(face, row);
  }

  string row_key(const Spec& s, const Layout* layout, int e) const {
    string key = key_of({int64_t(reinterpret_cast<intptr_t>(layout)), e, s.closure, s.open});
    for (int j = s.first; j < s.last; j++) key += element_key(j, e, s.cylindrical);
    bool by_face = s.cylindrical;
    for (int i = s.first + 1; i <= s.last && i < n_slabs; i++) by_face |= medium_changes(i, e);
    if (s.closure || by_face) {
      const int j = s.last, m = p.medium(j, e), profile = p.media[m].profile;
      const bool by_range = profile >= 0 && p.profiles[profile].r.size() > 1;
      key += key_of({m, rounded(p.edge(j, e + 1) - p.edge(j, e)),
                     profile >= 0 ? rounded(p.edge(j, e)) : 0, by_range ? rounded(p.middle(j)) : 0,
                     by_face ? rounded(p.r[j]) : -1});
    }
    return key;
  }

  // +1 where line l has fluid above and solid below in a slab, -1 the reverse.
  int wet_side(int slab, int l) const {
    const int above = p.kind(slab, l - 1), below = p.kind(slab, l);
    if (above == kFluid && below == kSolid) return 1;
    return above == kSolid && below == kFluid ? -1 : 0;
  }

  string line_key(const Spec& s) const {
    vector<int64_t> key = {s.cylindrical ? s.first : -1, s.cylindrical ? s.last : -1, s.open};
    for (int j = s.first; j < s.last; j++)
      for (int l = 1; l < n_rows; l++)
        if (wet_side(j, l)) {
          key.push_back(l);
          key.push_back(rounded(p.edge(j + 1, l) - p.edge(j, l)));
        }
    for (int j = s.first; j < s.last; j++) key.push_back(rounded(p.r[j + 1] - p.r[j]));
    return key_of(key);
  }

  // ---- numbering

  vector<int> kinds_of(int slab) const {
    vector<int> out(n_rows);
    for (int e = 0; e < n_rows; e++) out[e] = p.kind(slab, e);
    return out;
  }

  // Whether the last face also holds the unknowns of the slab after it: behind it
  // come layers in the media of that slab, or its values are given and the
  // traction across it is part of the problem.
  bool sees_beyond(const Spec& s) const { return s.closure || (s.right && s.last < n_slabs); }

  // Outgoing layers beyond the last face and, the set twice so that its reflection
  // is squared, behind the first.
  static int layers_beyond(const Spec& s) { return s.closure * int(kLayers.size()); }
  static int layers_behind(const Spec& s) { return s.open ? 2 * int(kLayers.size()) : 0; }
  // Column of end k of the layers, counted from their face; -1 where they stop.
  int beyond_column(const Spec& s, int k) const {
    return k < layers_beyond(s) ? (s.last - s.first) * order + k : -1;
  }
  int behind_column(const Spec& s, int k) const {
    if (k == 0 || k >= layers_behind(s)) return k == 0 ? 0 : -1;
    return (s.last - s.first) * order + std::max(0, layers_beyond(s) - 1) + k;
  }

 public:
  std::shared_ptr<const Layout> layout(const Spec& s) {
    vector<int64_t> id = {
        s.last - s.first, s.left, s.right, s.closure, s.port < 0 ? -1 : s.port - s.first,
        s.first == 0, s.open};
    for (int j = s.first; j <= s.last; j++)
      if (j < s.last || sees_beyond(s))
        for (int kind : kinds_of(j)) id.push_back(kind);
    auto& slot = layouts_[key_of(id)];
    if (!slot) slot = make_layout(s);
    return slot;
  }

 private:
  std::shared_ptr<const Layout> make_layout(const Spec& s) const {
    auto out = std::make_shared<Layout>();
    Layout& t = *out;
    const int behind = (s.last - s.first) * order;  // column of the last face
    const int nc = t.n_columns = behind + 1 + std::max(0, layers_beyond(s) - 1) +
                                 std::max(0, layers_behind(s) - 1);
    t.columns.assign(nc, Column::kLines);
    vector<vector<int>> before(nc), after(nc);  // kinds on both sides of a column
    for (int i = s.first; i <= s.last; i++) {
      const int c = (i - s.first) * order;
      t.columns[c] = Column::kEdge;
      if (i > s.first) before[c] = kinds_of(i - 1);
      if (i < s.last || sees_beyond(s)) after[c] = kinds_of(i);
      if (i < s.last)
        for (int a = 1; a < order; a++) before[c + a] = after[c + a] = kinds_of(i);
    }
    for (int c = behind + 1; c < nc; c++) {
      t.columns[c] = Column::kEdge;
      before[c] = after[c] = kinds_of(s.last);
    }
    for (int k = 1; k < layers_behind(s); k++)
      before[behind_column(s, k)] = after[behind_column(s, k)] = kinds_of(s.first);
    if (s.port >= 0) t.columns[(s.port - s.first) * order] = Column::kPort;
    if (s.left) t.columns[0] = Column::kLeft;
    if (s.right) t.columns[behind] = Column::kRight;
    const auto active = [&](int c, int row, int b, int f) {
      const bool on_axis = s.first == 0 && !s.open && c == 0;
      return !(on_axis && f == 1) && has_field(before[c], after[c], row, b, f);
    };
    // Lines between the rows, then the faces.
    t.on_line.assign(size_t(n_rows + 1) * nc * kFields, -1);
    t.line_start.assign(n_rows + 2, 0);
    for (int l = 0; l <= n_rows; l++) {
      int count = 0;
      for (int c = 0; c < nc; c++) {
        if (t.columns[c] == Column::kLeft || t.columns[c] == Column::kRight) continue;
        for (int f = 0; f < kFields; f++)
          if (active(c, std::min(l, n_rows - 1), l == n_rows ? order : 0, f))
            t.on_line[(l * nc + c) * kFields + f] = count++;
      }
      t.line_start[l + 1] = t.line_start[l] + count;
    }
    const auto number_face = [&](Column which, vector<int>& number, int& count) {
      number.assign(size_t(face_nodes()) * kFields, -1);
      const auto found = std::find(t.columns.begin(), t.columns.end(), which);
      if (found == t.columns.end()) return;
      const int c = int(found - t.columns.begin());
      for (int g = 0; g < face_nodes(); g++) {
        const int row = std::min(g / order, n_rows - 1);
        for (int f = 0; f < kFields; f++)
          if (active(c, row, g - row * order, f)) number[g * kFields + f] = count++;
      }
    };
    number_face(Column::kPort, t.on_port, t.n_port);
    number_face(Column::kLeft, t.on_left, t.n_left);
    number_face(Column::kRight, t.on_right, t.n_right);
    // Rows: eliminated edges, port, top line, bottom line, given faces.
    t.rows.resize(n_rows);
    for (int e = 0; e < n_rows; e++) {
      RowLayout& row = t.rows[e];
      row.position.assign(size_t(nc) * n * kFields, -1);
      int count = 0;
      const auto place = [&](int c, int b, int f) {
        row.position[(c * n + b) * kFields + f] = count++;
      };
      const auto section = [&](int& size, const auto& number) {
        const int start = count;
        number();
        size = count - start;
      };
      section(row.n_eliminated, [&] {
        for (int c = nc - 1; c >= 0; c--) {
          if (t.columns[c] != Column::kEdge) continue;
          const int start = count;
          for (int b = 1; b < order; b++)
            for (int f = 0; f < kFields; f++)
              if (active(c, e, b, f)) place(c, b, f);
          if (count > start) row.edge_blocks.push_back({start, count - start});
        }
      });
      section(row.n_port, [&] {
        for (int c = 0; c < nc; c++)
          if (t.columns[c] == Column::kPort)
            for (int b = 1; b < order; b++)
              for (int f = 0; f < kFields; f++)
                if (active(c, e, b, f)) {
                  place(c, b, f);
                  row.port.push_back(t.on_port[(e * order + b) * kFields + f]);
                }
      });
      for (int side = 0; side < 2; side++)
        section(side ? row.n_bottom : row.n_top, [&] {
          for (int c = 0; c < nc; c++)
            for (int f = 0; f < kFields; f++)
              if (t.on_line[((e + side) * nc + c) * kFields + f] >= 0) place(c, side * order, f);
        });
      section(row.n_given, [&] {
        for (int c = 0; c < nc; c++) {
          const bool left = t.columns[c] == Column::kLeft;
          if (!left && t.columns[c] != Column::kRight) continue;
          for (int b = 0; b < n; b++)
            for (int f = 0; f < kFields; f++) {
              const int q = (left ? t.on_left : t.on_right)[(e * order + b) * kFields + f];
              if (q < 0) continue;
              place(c, b, f);
              row.given.push_back(left ? q : q + t.n_left);
            }
        }
      });
      row.size = count;
    }
    return out;
  }

 public:
  // Whether field f is an unknown at node b of a row, between two columns of
  // kinds (either may be empty). Pressure vanishes on a void and at the top of
  // the mesh, displacement on a rigid row or floor.
  bool has_field(const vector<int>& before, const vector<int>& after, int row, int b,
                 int f) const {
    bool present = false, released = false, clamped = false;
    const auto look = [&](int e) {
      for (const vector<int>* kinds : {&before, &after}) {
        if (kinds->empty()) continue;
        const int kind = (*kinds)[e];
        present |= f == 0 ? kind == kFluid : kind == kSolid;
        released |= kind == kVoid;
        clamped |= kind == kRigid;
      }
    };
    if (b > 0 && b < order) {
      look(row);
    } else {
      const int line = row + (b == order);
      if (line > 0) look(line - 1);
      if (line < n_rows) look(line);
      released |= line == 0 || (line == n_rows && p.floor != kRigid);
      clamped |= line == n_rows && p.floor == kRigid;
    }
    return present && !(f == 0 ? released : clamped);
  }

 private:
  // ---- matrices

  // Position in a row of unknown q, (a n + b) fields + f, of an element or a layer
  // whose first column is c; -1 if it is none.
  int position(const Layout& t, int e, int c, int n_fields, int q) const {
    const int node = q / n_fields, column = c + node / n;
    if (column >= t.n_columns) return -1;
    const int f = Elements::field(n_fields, q % n_fields);
    return t.rows[e].position[(column * n + node % n) * kFields + f];
  }

  // Matrix of one row over all its nodes, elements condensed on their edges.
  Matrix assembled_row(const Spec& s, const Layout& t, int e) const {
    const RowLayout& row = t.rows[e];
    Matrix m = Matrix::Zero(row.size, row.size);
    const auto add = [&](const Matrix& k, const vector<int>& where) {
      for (size_t v = 0; v < where.size(); v++)
        for (size_t u = 0; u < where.size(); u++)
          if (where[u] >= 0 && where[v] >= 0) m(where[u], where[v]) += k(u, v);
    };
    for (int j = s.first; j < s.last; j++) {
      if (p.kind(j, e) < kFluid) continue;
      const int nf = el.fields(j, e);
      vector<int> inside, edge;
      el.split(nf, inside, edge);
      for (int& q : edge) q = position(t, e, (j - s.first) * order, nf, q);
      const string key = element_key(j, e, s.cylindrical);
      const auto found = elements_.find(key);
      add(found != elements_.end() ? *found->second : el.condensed(j, e, s.cylindrical), edge);
    }
    const auto add_layers = [&](const Elements::Layers& layers, int nf, int count,
                                const auto& column) {
      for (int l = 0; l < count; l++) {
        vector<int> where(2 * n * nf, -1);
        for (int side = 0; side < 2; side++)
          if (const int c = column(l + side); c >= 0)
            for (int q = 0; q < n * nf; q++) where[side * n * nf + q] = position(t, e, c, nf, q);
        add(el.layer(layers, layer_length(l)), where);
      }
    };
    if (s.closure && p.kind(s.last, e) >= kFluid)
      add_layers(el.layers(s.last, e), el.fields(s.last, e), layers_beyond(s),
                 [&](int k) { return beyond_column(s, k); });
    if (s.open && p.kind(s.first, e) >= kFluid)
      add_layers(el.layers_behind(s.first, e, s.cylindrical), el.fields(s.first, e),
                 layers_behind(s), [&](int k) { return behind_column(s, k); });
    for (int i = s.first + 1; i <= s.last && i < n_slabs; i++)
      if (i < s.last || s.closure || s.right)
        face_terms(
            s, i, e,
            [&](int b, int f) {
              return row.position[((i - s.first) * order * n + b) * kFields + f];
            },
            [&](int q, int u, Complex v) {
              m(q, u) += v;
              if (q != u) m(u, q) += v;
            });
    return m;
  }

  // Terms on a face between two media: the traction between a fluid and a solid,
  // and what the change of unknown to sqrt(r) p leaves. add(unknown, unknown, v)
  // is called once for the two entries of a symmetric matrix.
  template <class Position, class Add>
  void face_terms(const Spec& s, int face, int e, const Position& position, const Add& add) const {
    const int before = p.kind(face - 1, e), after = p.kind(face, e);
    const bool to_scaled = s.cylindrical && face == n_near;
    const bool from_echo = s.cylindrical && face == p.n_open;
    const double weight = el.weight(face - 1, p.r[face], s.cylindrical);
    if ((before == kFluid && after == kSolid) || (before == kSolid && after == kFluid)) {
      const double sign = before == kFluid ? 1 : -1;
      const Complex half = p.stretch(e) * (.5 * (p.edge(face, e + 1) - p.edge(face, e)));
      for (int b = 0; b < n; b++) {
        const int a = position(b, 0), u = position(b, 1);
        if (a < 0 || u < 0) continue;
        add(a, u, -sign * el.ref.w[b] * half * weight);
      }
    }
    if (s.cylindrical ? !to_scaled && !from_echo : !medium_changes(face, e)) return;
    const auto beyond = el.half_mass(face, face, e), here = el.half_mass(face - 1, face, e);
    for (int b = 0; b < n; b++)
      for (int f = 0; f < kFields; f++) {
        const int q = position(b, f);
        if (q < 0) continue;
        Complex value = 0;
        if (to_scaled || !s.cylindrical) value += beyond[b][f];
        if (from_echo || !s.cylindrical) value -= here[b][f];
        add(q, q, value * weight / p.r[face]);
      }
  }

  // The row condensed on its port, lines and given nodes. The leading block
  // holds the inverse of the port's, its row the port in terms of the rest.
  template <class T>
  MatrixOf<T> condensed_row(const Spec& s, const Layout& t, int e) const {
    const RowLayout& row = t.rows[e];
    Matrix m = assembled_row(s, t, e);
    for (const auto& [start, size] : row.edge_blocks) eliminate(m, start, size);
    const int rest = row.size - row.n_eliminated, np = row.n_port;
    Matrix q = m.bottomRightCorner(rest, rest);
    if (np) {
      const Matrix inverse = Matrix(q.topLeftCorner(np, np)).partialPivLu().inverse();
      const Matrix to_port = -inverse * q.topRightCorner(np, rest - np);
      q.bottomRightCorner(rest - np, rest - np) += q.bottomLeftCorner(rest - np, np) * to_port;
      q.topLeftCorner(np, np) = inverse;
      q.topRightCorner(np, rest - np) = to_port;
      q.bottomLeftCorner(rest - np, np) = to_port.transpose();
    }
    return q.template cast<T>();
  }

  template <class Matrix>
  static Matrix columns(const Matrix& m, int start, int size, const vector<int>& which) {
    Matrix out(size, which.size());
    for (size_t i = 0; i < which.size(); i++) out.col(i) = m.block(start, which[i], size, 1);
    return out;
  }

  // Schur complement of an edge on the unknowns after it that it touches.
  template <class Matrix>
  static void eliminate(Matrix& m, int start, int size) {
    vector<int> touched;
    for (int q = start + size; q < m.cols(); q++)
      if (m.block(start, q, size, 1).cwiseAbs().maxCoeff() > 0) touched.push_back(q);
    if (touched.empty()) return;
    const Matrix b = columns(m, start, size, touched);
    const Matrix update =
        b.transpose() * Matrix(m.block(start, start, size, size)).partialPivLu().solve(b);
    m(touched, touched) -= update;
  }

  // Traction between fluid and solid along line l: visit(column of the pressure,
  // column of the displacement, its field, coefficient).
  template <class Visit>
  void traction(const Spec& s, int l, const Visit& visit) const {
    if (l == 0 || l == n_rows) return;
    for (int j = s.first; j < s.last; j++) {
      const double side = wet_side(j, l), half = .5 * (p.r[j + 1] - p.r[j]);
      if (side == 0) continue;
      const double rise = .5 * (p.edge(j + 1, l) - p.edge(j, l));
      for (int a = 0; a < n; a++) {
        const double r = p.r[j] + half * (1 + el.ref.x[a]);
        const double weight = side * el.ref.w[a] * el.weight(j, r, s.cylindrical);
        const int c = (j - s.first) * order + a;
        visit(c, c, 1, Complex(weight * rise));
        visit(c, c, 2, Complex(-weight * half));
      }
    }
    const auto along_layers = [&](double side, int count, const auto& column) {
      for (int k = 0; k < count && side != 0; k++)
        for (int a = 0; a < 2; a++)
          for (int b = 0; b < 2; b++)
            if (column(k + a) >= 0 && column(k + b) >= 0)
              visit(column(k + a), column(k + b), 2, -side * layer_length(k) / 4.);
    };
    if (s.closure)
      along_layers(wet_side(s.last, l), layers_beyond(s),
                   [&](int k) { return beyond_column(s, k); });
    if (s.open)
      along_layers(wet_side(s.first, l) * el.weight(s.first, p.r[s.first], s.cylindrical),
                   layers_behind(s), [&](int k) { return behind_column(s, k); });
  }

  // The same between two unknowns of the line: add(unknown, unknown, coefficient).
  template <class Add>
  void line_terms(const Spec& s, const Layout& t, int l, const Add& add) const {
    traction(s, l, [&](int c, int d, int f, Complex v) {
      const int i = t.on_line[(l * t.n_columns + c) * kFields];
      const int k = t.on_line[(l * t.n_columns + d) * kFields + f];
      if (i >= 0 && k >= 0) add(i, k, v);
    });
  }

  template <class T>
  static Eigen::Block<const MatrixOf<T>> coupling(const Layout& t, const Local<T>& local, int e) {
    const RowLayout& row = t.rows[e];
    return local.rows[e]->block(row.n_port, row.n_port + row.n_top, row.n_top, row.n_bottom);
  }

  // Block-tridiagonal elimination over the lines, from the top down.
  template <class T>
  void factorise(const Spec& s, Local<T>& local) const {
    vector<Matrix> pivots(n_rows + 1);  // rounded to T once all are known
    const Layout& t = *local.layout;
    local.pivots.resize(n_rows + 1);
    for (int l = 0; l <= n_rows; l++) {
      const int size = t.line_size(l);
      Matrix a = Matrix::Zero(size, size);
      if (l < n_rows) {
        const RowLayout& row = t.rows[l];
        a += local.rows[l]
                 ->block(row.n_port, row.n_port, row.n_top, row.n_top)
                 .template cast<Complex>();
      }
      if (l > 0) {
        const RowLayout& row = t.rows[l - 1];
        const int start = row.n_port + row.n_top;
        a += local.rows[l - 1]
                 ->block(start, start, row.n_bottom, row.n_bottom)
                 .template cast<Complex>();
      }
      line_terms(s, t, l, [&](int i, int k, Complex v) {
        a(i, k) += v;
        a(k, i) += v;
      });
      if (l > 0 && size && t.line_size(l - 1)) {
        const Matrix up = coupling(t, local, l - 1).template cast<Complex>();
        const Matrix update = up.transpose() * (pivots[l - 1] * up);
        // Rows above the line that resonate leave a large update and its rounding.
        // A large pivot alone is no sign of it: a thin solid slides along itself at
        // no cost, and there a correction adds more rounding than it removes.
        if (!(update.cwiseAbs().maxCoeff() < kMostGrowth * a.cwiseAbs().maxCoeff()))
          local.refined = true;
        a -= update;
      }
      if (size) pivots[l] = a.partialPivLu().inverse();
      local.pivots[l] = pivots[l].template cast<T>();
      local.bytes += size_t(size) * size * sizeof(T);
    }
  }
};

// ---------------------------------------------------------------------------
// The beginning of the range where it is open behind the source, as COUPLE does
// it with its option IREFL = 1 (R. B. Evans, COUPLE documentation, 2007). On the
// slabs [0, n_open) the field is the sum of two: the direct wave, with the source
// on the axis and nothing beyond that sends it back, and the echo, which leaves
// behind face 0 through outgoing layers. The global system holds the echo's
// slabs, on which the direct wave u is a load at face n_open: with D the reaction
// of its own slabs, source included, and E that of the echo's,
//   E (x - u) + D u + (what lies beyond) x = 0.

class Beginning {
 public:
  explicit Beginning(const Problem& whole)
      : direct_(alone(whole)),
        end_(whole.n_open),
        of_direct_(direct_, false),
        of_echo_(whole, false),
        given_direct_(of_direct_.build<Complex>({direct_spec()})[0]),
        given_echo_(of_echo_.build<Complex>({echo_spec()})[0]) {
    const Layout& t = *given_direct_->layout;
    Vector axis_load = Vector::Zero(t.n_port), reaction, back;
    for (int g = 0; g < of_direct_.face_nodes(); g++)
      if (t.on_port[g * kFields] >= 0) axis_load[t.on_port[g * kFields]] = direct_.source[g];
    // The direct wave on face n_open, from the load the source is there.
    const Vector still = Vector::Zero(t.n_right);
    of_direct_.solve(direct_spec(), *given_direct_, &still, &axis_load, nullptr, &reaction);
    const Vector load = -reaction;
    if (direct_.n_near > direct_.n_rows) {
      value_ = (reaction_of(direct_spec(), *given_direct_) + reaction_beyond())
                   .partialPivLu()
                   .solve(load);
    } else {
      const Spec freely = {0, direct_.n_near, false, false, 2, end_, true};
      of_direct_.solve(freely, *of_direct_.build<Complex>({freely})[0], nullptr, &load, &value_,
                       nullptr);
    }
    of_direct_.solve(direct_spec(), *given_direct_, &value_, &axis_load, &axis_, &reaction,
                     &direct_lines_);
    of_echo_.solve(echo_spec(), *given_echo_, &value_, nullptr, nullptr, &back, &echo_lines_);
    load_ = back - reaction;
    of_direct_.prune(), of_echo_.prune();
  }
  Beginning(const Beginning&) = delete;

  // The load on face n_open, numbered as the values given on it.
  const Vector& load() const { return load_; }
  const vector<int>& numbers() const { return given_direct_->layout->on_right; }
  size_t bytes() const { return of_direct_.bytes + of_echo_.bytes; }

  // What is to be added to the field of the global system on these slabs:
  // visit(solver, spec, layout, lines, port, given, sign) for each part.
  template <class Visit>
  void fields(const Visit& visit) const {
    visit(of_direct_, direct_spec(), *given_direct_->layout, direct_lines_, axis_, value_, 1.);
    visit(of_echo_, echo_spec(), *given_echo_->layout, echo_lines_, Vector(), value_, -1.);
  }

 private:
  // The direct wave's problem: the shape, the media and the sound speed at face
  // n_open go on to the end of the near zone, in slabs of the same length.
  static Problem alone(const Problem& whole) {
    Problem p = whole;
    const int end = whole.n_open, rows = whole.n_rows;
    double step = 0;
    for (int j = 0; j < whole.n_near; j++) step = std::max(step, whole.r[j + 1] - whole.r[j]);
    const double rest = whole.r[whole.n_near] - whole.r[end];
    const int more = int(std::ceil(rest / step - 1e-9));
    p.n_open = 0, p.n_near = end + more, p.n_slabs = p.n_near + 1;
    p.r.resize(end + 1), p.z.resize(size_t(end + 1) * (rows + 1));
    p.kinds.resize(size_t(end) * rows), p.media_of.resize(size_t(end) * rows);
    for (int i = 0; i <= more; i++) {
      p.r.push_back(whole.r[end] + rest * (i + 1) / more);
      for (int l = 0; l <= rows; l++) p.z.push_back(whole.edge(end, l));
      for (int e = 0; e < rows; e++) {
        p.kinds.push_back(whole.kind(end, e));
        p.media_of.push_back(whole.medium(end, e));
      }
    }
    for (size_t i = 0; i < p.profiles.size(); i++) {
      const Profile& all = whole.profiles[i];
      Profile& q = p.profiles[i];
      const double stop = whole.r[end];
      const size_t before = std::lower_bound(all.r.begin(), all.r.end(), stop) - all.r.begin();
      if (before == all.r.size()) continue;
      q.r.resize(before), q.speed.resize(before * q.z.size());
      q.r.push_back(stop);
      for (double depth : q.z) q.speed.push_back(all.at(stop, depth));
    }
    return p;
  }
  // What a local problem of the direct wave exerts on its given faces, as a matrix
  // over the values there.
  Matrix reaction_of(const Spec& s, const Local<Complex>& local) const {
    const int size = local.layout->n_left + local.layout->n_right;
    Matrix out(size, size);
#pragma omp parallel for schedule(dynamic, 8)
    for (int c = 0; c < size; c++) {
      const Vector x = Vector::Unit(size, c);
      Vector y;
      of_direct_.solve(s, local, &x, nullptr, nullptr, &y);
      out.col(c) = y;
    }
    return out;
  }

  // The same for all that lies beyond face n_open, one slab after the other from
  // the outgoing layers inwards, over the values on that face.
  Matrix reaction_beyond() {
    const int last = direct_.n_near - 1;
    vector<Spec> specs;
    for (int j = end_; j < last; j++) specs.push_back({j, j + 1, true, true, 0, -1, true});
    specs.push_back({last, last + 1, true, false, 2, last + 1, true});
    const auto locals = of_direct_.build<Complex>(specs);
    Matrix beyond = reaction_of(specs.back(), *locals.back());
    for (int i = int(specs.size()) - 2; i >= 0; i--) {
      const Matrix d = reaction_of(specs[i], *locals[i]);
      const int left = locals[i]->layout->n_left, right = locals[i]->layout->n_right;
      beyond = d.topLeftCorner(left, left) -
               d.topRightCorner(left, right) *
                   Matrix(d.bottomRightCorner(right, right) + beyond)
                       .partialPivLu()
                       .solve(d.bottomLeftCorner(right, left));
    }
    // The face also holds the unknowns of the slab before it.
    const vector<int>&here = locals[0]->layout->on_left, &all = numbers();
    Matrix out = Matrix::Zero(value_size(), value_size());
    for (size_t a = 0; a < here.size(); a++)
      for (size_t b = 0; b < here.size(); b++)
        if (here[a] >= 0 && here[b] >= 0 && all[a] >= 0 && all[b] >= 0)
          out(all[a], all[b]) = beyond(here[a], here[b]);
    return out;
  }
  int value_size() const { return given_direct_->layout->n_right; }

  Spec direct_spec() const { return {0, end_, false, true, 0, 0, true}; }
  Spec echo_spec() const { return {0, end_, false, true, 0, -1, true, true}; }

  const Problem direct_;
  const int end_;
  LocalSolver of_direct_, of_echo_;
  std::shared_ptr<const Local<Complex>> given_direct_, given_echo_;
  Vector value_, axis_, load_;
  vector<Vector> direct_lines_, echo_lines_;
};

// ---------------------------------------------------------------------------
// The global system on the faces.

class Solver {
 public:
  Solver(const Problem& problem, bool may_use_device)
      : p(problem),
        local_(problem, may_use_device),
        near_end_(problem.n_near > problem.n_rows ? std::max(1, problem.n_open)
                                                  : problem.n_near),
        exact_(problem.n_slabs),
        outgoing_(problem.n_slabs + 1),
        on_device_(problem.n_slabs + 1),
        field_(problem.n_slabs + 1) {
    number_faces();
    choose_stand_ins();
  }

  int iterations = 0, sections = 0;
  double residual = 0;
  bool may_give_up = false;  // where the iterations stall: another mesh follows
  bool gave_up = false;
  bool on_device() const { return local_.on_device; }

  // The range is solved in sections, outward from the source: as many slabs as
  // fit in memory, everything beyond them outgoing. One section is the exact
  // two-way solution; past it, what returns from a later section is left out of
  // the earlier ones, and leaves behind the first face of its own.
  bool run() {
    load_near();
    for (int first = p.n_near;;) {
      const int last = load_section(first);
      if (!solve_section(first, last)) return false;
      sections++;
      if (last == p.n_slabs) return true;
      first = last - kOverlap;
      exact_[last - 1].reset();
      sweep_.reset();
      for (int j = 0; j < first - 1; j++)
        exact_[j].reset(), outgoing_[j].reset(), on_device_[j].reset();
      forget_faces(first - 1);
      local_.prune();
    }
  }

  // Pressure at the receivers, range fastest.
  vector<Complex> receivers() {
    const int nr = int(p.receiver_r.size()), nz = int(p.receiver_z.size());
    const double nan = std::numeric_limits<double>::quiet_NaN();
    vector<Complex> out(size_t(nr) * nz, Complex(nan, nan));
    vector<vector<int>> in_slab(p.n_slabs);
    for (int i = 0; i < nr; i++) in_slab[slab_at(p.receiver_r[i])].push_back(i);
    if (near_by_slab())
      for (int j = p.n_near - 1; j >= near_end_; j--)
        field_[j] = inward_[j] * field_[j + 1] + held_[j];
    near_receivers(in_slab, out);
    // The face behind the last slab is the port of the slab that closes the range.
    {
      const Spec s = exact_spec(p.n_slabs - 1, p.n_slabs);
      const auto local = local_.build<Complex>({s})[0];
      const Layout& t = *local->layout;
      const Vector given = to_local(field_[p.n_slabs - 1], p.n_slabs - 1, t.on_left, t.n_left);
      Vector port;
      local_.solve(s, *local, &given, nullptr, &port, nullptr);
      field_[p.n_slabs] = Vector::Zero(n_face(p.n_slabs));
      add_face(field_[p.n_slabs], p.n_slabs, t.on_port, port.data());
    }
    vector<int> slabs;
    for (int j = near_end_; j < p.n_slabs; j++)
      if (!in_slab[j].empty()) slabs.push_back(j);
    // What only the iterations read makes room for the slabs of the receivers.
    sweep_.reset();
    outgoing_.clear();
    on_device_.clear();
    local_.prune();
    for (size_t start = 0; start < slabs.size(); start += kBatch) {
      vector<Spec> specs;
      for (size_t i = start; i < std::min(slabs.size(), start + kBatch); i++)
        specs.push_back({slabs[i], slabs[i] + 1, true, true, 0, -1, slabs[i] < p.n_near});
      auto locals = local_.build<Complex>(specs);
#pragma omp parallel for schedule(dynamic)
      for (int q = 0; q < int(specs.size()); q++) {
        const int j = specs[q].first;
        const Layout& t = *locals[q]->layout;
        const auto alone = without_echo_.find(j + 1);
        Vector given(t.n_left + t.n_right), reaction;
        given << to_local(field_[j], j, t.on_left, t.n_left),
            to_local(alone == without_echo_.end() ? field_[j + 1] : alone->second, j + 1,
                     t.on_right, t.n_right);
        vector<Vector> lines;
        local_.solve(specs[q], *locals[q], &given, nullptr, nullptr, &reaction, &lines);
        sample(specs[q], t, j, lines, Vector(), given, in_slab[j], out);
      }
      locals.clear();
      local_.prune();
      local_.trim();
    }
    return out;
  }

 private:
  using Faces = vector<Vector>;
  const Problem& p;
  LocalSolver local_;
  // The near zone out to face near_end_ as one local problem. That is all of it
  // where it has fewer slabs than rows; else it is the first, or those where the
  // echo is a wave of its own, and the others are eliminated in turn:
  // x[j] = inward_[j] x[j+1] + held_[j].
  int near_end_;
  std::unique_ptr<const Beginning> beginning_;  // where it is open behind the source
  std::shared_ptr<const Local<Complex>> near_;
  vector<Matrix> inward_;
  Faces held_;
  Matrix near_matrix_, near_open_;  // its reaction, and what turns a load on its
  Vector near_load_;                // last face into the value there
  // Per slab: with both faces given; per face: the slab before it and layers.
  vector<std::shared_ptr<const Local<Complex>>> exact_;
  vector<std::shared_ptr<const Local<Single>>> outgoing_;
  // The outgoing problems of the faces past the near zone where a CUDA device
  // sweeps over them, instead of outgoing_, and the sweep of the section.
  vector<std::shared_ptr<const star_cuda::Problem>> on_device_;
  std::unique_ptr<star_cuda::Sweep> sweep_;
  vector<int> starts_;  // of the unknowns of each face in the vectors of the sweep
  Faces field_;
  // The first face of the section and, past the near zone, the slab before it with
  // layers behind, through which an echo leaves.
  int start_ = 0;
  std::shared_ptr<const Local<Complex>> before_;
  std::unordered_map<int, Vector> without_echo_;  // the field there, of the section before
  vector<int> stand_in_;  // the face whose outgoing problem serves for each
  vector<vector<int>> numbers_;  // of (node, field), per distinct face
  vector<int> number_of_, sizes_;

  int n_face(int face) const { return sizes_[number_of_[face]]; }

  int slab_at(double r) const {
    const auto after = std::upper_bound(p.r.begin(), p.r.end(), r);
    return std::clamp(int(after - p.r.begin()) - 1, 0, p.n_slabs - 1);
  }

  // Drop the field on the faces before `end`, but for those receivers() reads: the
  // last one of the near zone and the two of each slab that holds a receiver.
  void forget_faces(int end) {
    vector<char> read(p.n_slabs + 1, false);
    read[p.n_near] = true;
    for (const double r : p.receiver_r) read[slab_at(r)] = read[slab_at(r) + 1] = true;
    for (int j = p.n_near; j < end; j++)
      if (!read[j]) field_[j] = Vector();
  }

  void number_faces() {
    std::unordered_map<string, int> known;
    const auto kinds = [&](int j) {
      vector<int> out(p.n_rows);
      for (int e = 0; e < p.n_rows; e++) out[e] = p.kind(j, e);
      return out;
    };
    for (int j = 0; j <= p.n_slabs; j++) {
      const vector<int> before = kinds(std::max(0, j - 1)), after = kinds(j);
      vector<int64_t> id(before.begin(), before.end());
      id.insert(id.end(), after.begin(), after.end());
      id.push_back(j == 0);
      const auto [it, fresh] = known.emplace(key_of(id), int(numbers_.size()));
      number_of_.push_back(it->second);
      if (!fresh) continue;
      vector<int> number(size_t(local_.face_nodes()) * kFields, -1);
      int count = 0;
      for (int g = 0; g < local_.face_nodes(); g++) {
        const int row = std::min(g / p.order, p.n_rows - 1);
        for (int f = 0; f < kFields; f++)
          if (!(j == 0 && f == 1) && local_.has_field(before, after, row, g - row * p.order, f))
            number[g * kFields + f] = count++;
      }
      numbers_.push_back(number);
      sizes_.push_back(count);
    }
  }

  // The middle face of each run of faces that differ little serves for the run, so
  // that what it misses before and after it cancels.
  void choose_stand_ins() {
    for (int j = 0; j <= p.n_slabs; j++) stand_in_.push_back(j);
    for (int a = p.n_near + 1, b; a <= p.n_slabs; a = b) {
      for (b = a + 1; b <= p.n_slabs && alike(a, b);) b++;
      for (int j = a; j < b; j++) stand_in_[j] = (a + b - 1) / 2;
    }
  }

  // Whether the outgoing problems of the faces a to j can be one. Where shear waves
  // are slower than sound in water, sharing costs more iterations than it saves.
  bool alike(int a, int j) const {
    const double width = p.r[a] - p.r[a - 1];
    if (std::fabs(p.r[j] - p.r[j - 1] - width) > 1e-3 * width) return false;
    for (int side = 0; side < 2; side++) {
      const int k = j - side, first = a - side;
      for (int l = 0; l <= p.n_rows; l++)
        if (std::fabs(p.edge(k, l) - p.edge(first, l)) > 2 * kShared * 2 * kPi) return false;
      for (int e = 0; e < p.n_rows; e++) {
        const int m = p.medium(first, e), profile = p.media[m].profile;
        if (p.kind(k, e) != p.kind(first, e) || p.medium(k, e) != m) return false;
        if (p.kind(first, e) == kSolid && p.media[m].cs.real() < 1) return false;
        if (p.kind(first, e) < kFluid || profile < 0 || p.profiles[profile].r.size() < 2) continue;
        const double depth = .5 * (p.edge(first, e) + p.edge(first, e + 1));
        const Complex ratio = p.profiles[profile].at(p.middle(k), depth) /
                              p.profiles[profile].at(p.middle(first), depth);
        if (std::abs(ratio - 1.) * (p.r[j] - p.r[a - 1]) > 8 * kSharedPhase) return false;
      }
    }
    return true;
  }

  // Values of a face in the numbering of a local problem, and back.
  Vector to_local(const Vector& x, int face, const vector<int>& number, int size) const {
    Vector out = Vector::Zero(size);
    const vector<int>& mine = numbers_[number_of_[face]];
    for (size_t i = 0; i < mine.size(); i++)
      if (number[i] >= 0 && mine[i] >= 0) out[number[i]] = x[mine[i]];
    return out;
  }
  void add_face(Vector& x, int face, const vector<int>& number, const Complex* values) const {
    const vector<int>& mine = numbers_[number_of_[face]];
    for (size_t i = 0; i < mine.size(); i++)
      if (number[i] >= 0 && mine[i] >= 0) x[mine[i]] += values[number[i]];
  }

  // Its port is the face the source, or the direct wave, is a load on.
  Spec near_spec() const {
    const int loaded = p.n_open < near_end_ ? p.n_open : -1;
    return {0, near_end_, false, true, 0, loaded, true, p.n_open > 0};
  }
  bool near_by_slab() const { return near_end_ < p.n_near; }
  // Slab j between given faces; the last one of a section ends in the layers, the
  // set used twice so that its reflection is squared.
  Spec exact_spec(int j, int last) const {
    if (j == last - 1) return {j, j + 1, true, false, 2, j + 1, false};
    return {j, j + 1, true, true, 0, -1, j < p.n_near};
  }
  Spec outgoing_spec(int face) const {
    if (face == p.n_near && !near_by_slab())
      return {0, face, false, false, 1, face, true, p.n_open > 0};
    return {face - 1, face, true, false, 1, face, face == p.n_near};
  }

  // The first face of a section past the near zone, on its slab: with its value
  // given, or for a load on it with layers beyond.
  Spec before_spec() const { return {start_ - 1, start_, false, true, 0, -1, false, true}; }
  Spec start_spec() const { return {start_ - 1, start_, false, false, 1, start_, false, true}; }

  void load_near() {
    if (p.n_open) {
      beginning_ = std::make_unique<const Beginning>(p);
      local_.bytes += beginning_->bytes();
    }
    near_ = local_.build<Complex>({near_spec()})[0];
    if (!near_by_slab()) return;
    prepare(near_end_, p.n_near, p.n_slabs, false);
    outgoing_[p.n_near] = local_.build<Single>({outgoing_spec(p.n_near)})[0];
    inward_.resize(p.n_near);
    held_.resize(p.n_near);
    const auto columns = [](int n, const auto& column) {
      Matrix m(n, n);
#pragma omp parallel for schedule(dynamic, 8)
      for (int c = 0; c < n; c++) m.col(c) = column(Vector(Vector::Unit(n, c)));
      return m;
    };
    Matrix reaction =
        columns(n_face(near_end_), [&](const Vector& x) { return near_problem(x, false); });
    Vector load = near_problem(Vector::Zero(n_face(near_end_)), true);
    Matrix last;
    for (int j = near_end_; j < p.n_near; j++) {
      const Matrix d = slab_matrix(j, p.n_slabs);
      const int left = n_face(j), right = n_face(j + 1);
      const auto pivot = Matrix(reaction + d.topLeftCorner(left, left)).partialPivLu();
      inward_[j] = -pivot.solve(d.topRightCorner(left, right));
      held_[j] = -pivot.solve(load);
      last = d.bottomRightCorner(right, right);
      reaction = last + d.bottomLeftCorner(right, left) * inward_[j];
      load = d.bottomLeftCorner(right, left) * held_[j];
      exact_[j].reset();
    }
    near_matrix_ = reaction;
    near_load_ = load;
    // The last slab with layers behind it, its own inner face held at zero.
    const Matrix held =
        columns(n_face(p.n_near), [&](const Vector& q) { return behind(p.n_near, nullptr, &q); });
    near_open_ =
        Matrix(held.partialPivLu().inverse() - last + near_matrix_).partialPivLu().inverse();
    local_.prune();
  }

  // Factorise the slabs and faces from `first` on, until the next ones, taken to be
  // as large as the last, would not fit; returns the face the section ends at.
  int load_section(int first) {
    double vectors = 0;
    int last = first;
    start_ = first;
    if (first > p.n_near) {
      prepare(first - 1, first, p.n_slabs, false);
      before_ = local_.build<Complex>({before_spec()})[0];
      outgoing_[first] = local_.build<Single>({start_spec()})[0];
    }
    while (last < p.n_slabs) {
      const int next = std::min(p.n_slabs, last + kBatch);
      const int added = next - last;
      const double before = local_.bytes + vectors;
      prepare(last, next, p.n_slabs, true);
      for (int j = last; j < next; j++) vectors += double(kBasis) * n_face(j) * sizeof(Complex);
      last = next;
      const double now = local_.bytes + vectors;
      const double growth = (now - before) * std::min(kBatch, p.n_slabs - last) / added;
      if (last - first >= kShortestSection && now + growth > p.memory) break;
    }
    if (last < p.n_slabs) {
      exact_[last - 1].reset();
      prepare(last - 1, last, last, false);
    }
    return last;
  }

  // Local problems of slabs and, if asked, faces [a, b) of a section that ends
  // at `last`.
  void prepare(int a, int b, int last, bool faces) {
    const auto fill = [&](auto& targets, int from, int to, const auto& spec, const auto& build) {
      vector<Spec> specs;
      vector<int> wanted;
      for (int j = from; j < to; j++)
        if (!targets[j]) wanted.push_back(j), specs.push_back(spec(j));
      if (specs.empty()) return;
      const auto made = build(specs);
      for (size_t i = 0; i < made.size(); i++) targets[wanted[i]] = made[i];
    };
    fill(
        exact_, a, b, [&](int j) { return exact_spec(j, last); },
        [&](const auto& specs) { return local_.build<Complex>(specs); });
    if (faces) {
      // The device takes the faces past the near zone.
      const int host_end = local_.on_device ? std::min(b, p.n_near + 1) : b;
      const auto spec = [&](int j) { return outgoing_spec(stand_in_[j]); };
      fill(outgoing_, a, host_end, spec,
           [&](const auto& specs) { return local_.build<Single>(specs); });
      fill(on_device_, std::max(a, host_end), b, spec,
           [&](const auto& specs) { return local_.build_on_device(specs); });
    }
    local_.trim();
  }

  // Reactions of slab j on its two faces for the values given there.
  void react(int j, int last, const Vector* left, const Vector* right, Vector* on_left,
             Vector* on_right) const {
    const Layout& t = *exact_[j]->layout;
    Vector given = Vector::Zero(t.n_left + t.n_right), reaction;
    if (left) given.head(t.n_left) = to_local(*left, j, t.on_left, t.n_left);
    if (right && t.n_right) given.tail(t.n_right) = to_local(*right, j + 1, t.on_right, t.n_right);
    local_.solve(exact_spec(j, last), *exact_[j], &given, nullptr, nullptr, &reaction);
    if (on_left) add_face(*on_left, j, t.on_left, reaction.data());
    if (on_right && t.n_right) add_face(*on_right, j + 1, t.on_right, reaction.data() + t.n_left);
  }

  // Value on a face from the one before it, or for a load on it, everything
  // beyond being outgoing; `on_before`: what the load exerts on the one before.
  Vector outgoing(int face, const Vector* before, const Vector* load,
                  Vector* on_before = nullptr) const {
    if (face == p.n_near && near_by_slab()) return near_open_ * *load;
    return behind(face, before, load, on_before);
  }

  Vector behind(int face, const Vector* before, const Vector* load,
                Vector* on_before = nullptr) const {
    const Spec s = face == start_ && face > p.n_near ? start_spec() : outgoing_spec(face);
    const Layout& t = *outgoing_[face]->layout;
    Vector given, on_port, value, reaction;
    if (before) given = to_local(*before, face - 1, t.on_left, t.n_left);
    if (load) on_port = to_local(*load, face, t.on_port, t.n_port);
    local_.solve(s, *outgoing_[face], before ? &given : nullptr,
                 load ? &on_port : nullptr, &value, on_before ? &reaction : nullptr);
    Vector out = Vector::Zero(n_face(face));
    add_face(out, face, t.on_port, value.data());
    if (on_before) {
      *on_before = Vector::Zero(n_face(face - 1));
      add_face(*on_before, face - 1, t.on_left, reaction.data());
    }
    return out;
  }

  // Reaction of the near zone on its last face for the values there and, if
  // `source`, the source.
  Vector near_reaction(const Vector& x, bool source) const {
    if (!near_by_slab()) return near_problem(x, source);
    Vector out = near_matrix_ * x;
    if (source) out += near_load_;
    return out;
  }

  // The same for the local problem near_ and, if wanted, the field on its port
  // and the lines.
  Vector near_problem(const Vector& x, bool source, Vector* on_port = nullptr,
                      vector<Vector>* lines = nullptr, Vector* values = nullptr) const {
    const Layout& t = *near_->layout;
    const Vector given = to_local(x, near_end_, t.on_right, t.n_right);
    Vector load, reaction, direct;
    if (source && beginning_) {
      direct = Vector::Zero(n_face(p.n_open));
      add_face(direct, p.n_open, beginning_->numbers(), beginning_->load().data());
      if (t.n_port) load = to_local(direct, p.n_open, t.on_port, t.n_port);
    } else if (source) {
      load = Vector::Zero(t.n_port);
      for (int g = 0; g < local_.face_nodes(); g++)
        if (t.on_port[g * kFields] >= 0) load[t.on_port[g * kFields]] = p.source[g];
    }
    local_.solve(near_spec(), *near_, &given, load.size() ? &load : nullptr,
                 t.n_port ? on_port : nullptr, &reaction, lines);
    if (values) *values = given;
    Vector out = Vector::Zero(n_face(near_end_));
    add_face(out, near_end_, t.on_right, reaction.data());
    if (source && beginning_ && !t.n_port) out -= direct;
    return out;
  }

  // Reaction on the first face of the section of all that lies before it, for the
  // values there.
  Vector start_reaction(const Vector& x) const {
    if (start_ == p.n_near) return near_reaction(x, false);
    const Layout& t = *before_->layout;
    const Vector given = to_local(x, start_, t.on_right, t.n_right);
    Vector reaction, out = Vector::Zero(n_face(start_));
    local_.solve(before_spec(), *before_, &given, nullptr, nullptr, &reaction);
    add_face(out, start_, t.on_right, reaction.data());
    return out;
  }

  // The system of the section of faces [first, last): y = A x.
  void multiply(int first, int last, const Faces& x, Faces& y) const {
    for (int j = first; j < last; j++) y[j] = Vector::Zero(n_face(j));
    y[first] = start_reaction(x[first]);
    Faces right(last);
#pragma omp parallel for schedule(dynamic)
    for (int j = first; j < last; j++) {
      const bool ends = j + 1 == last;
      if (!ends) right[j] = Vector::Zero(n_face(j + 1));
      react(j, last, &x[j], ends ? nullptr : &x[j + 1], &y[j], ends ? nullptr : &right[j]);
    }
    for (int j = first; j + 1 < last; j++) y[j + 1] += right[j];
  }

  // Block elimination with outgoing layers in place of what lies beyond a face:
  // the loads are brought back to the source, then the field marched outward.
  void precondition(int first, int last, const Faces& load, Faces& x) const {
    if (sweep_) return precondition_on_device(first, last, load, x);
    Faces y(last);
    Vector from;
    int loaded = last;  // past the last load there is nothing to bring back
    for (; loaded > first + 1 && load[loaded - 1].isZero(0); loaded--)
      y[loaded - 1] = Vector::Zero(n_face(loaded - 1));
    for (int j = loaded - 1; j >= first; j--) {
      const Vector q = j + 1 < loaded ? Vector(load[j] - from) : load[j];
      y[j] = outgoing(j, nullptr, &q, j > first ? &from : nullptr);
    }
    x[first] = y[first];
    for (int j = first + 1; j < last; j++) x[j] = y[j] + outgoing(j, &x[j - 1], nullptr);
  }

  // The first face is not in the sweep: it is solved between its halves.
  void precondition_on_device(int first, int last, const Faces& load, Faces& x) const {
    vector<Complex> q(starts_[last]), y;
    for (int j = first; j < last; j++) std::copy_n(load[j].data(), n_face(j), &q[starts_[j]]);
    bool idle = true;  // no load past the first face to bring back
    for (int j = first + 1; j < last && idle; j++) idle = load[j].isZero(0);
    if (idle)
      y.assign(q.size(), 0);
    else
      sweep_->inward(q, y);
    const Vector at_first = Eigen::Map<const Vector>(q.data(), n_face(first));
    const Vector value = outgoing(first, nullptr, &at_first);
    std::copy_n(value.data(), value.size(), y.data());
    sweep_->outward(y);
    for (int j = first; j < last; j++) x[j] = Eigen::Map<const Vector>(&y[starts_[j]], n_face(j));
  }

  void load_sweep(int first, int last) {
    starts_.assign(p.n_slabs + 1, 0);
    for (int j = first; j < last; j++) starts_[j + 1] = starts_[j] + n_face(j);
    // Where the unknowns of a local problem are in the vector of the sweep.
    const auto places = [&](int face, const vector<int>& number, int size) {
      vector<int> out(size, -1);
      const vector<int>& mine = numbers_[number_of_[face]];
      for (size_t i = 0; i < mine.size() && face >= first; i++)
        if (number[i] >= 0 && mine[i] >= 0) out[number[i]] = starts_[face] + mine[i];
      return out;
    };
    vector<star_cuda::Face> faces;
    for (int j = first + 1; j < last; j++) {
      const auto t = local_.layout(outgoing_spec(j));
      faces.push_back(
          {on_device_[j], places(j, t->on_port, t->n_port), places(j - 1, t->on_left, t->n_left)});
    }
    sweep_ = std::make_unique<star_cuda::Sweep>(faces, starts_[last]);
  }

  static Complex dot(int first, int last, const Faces& a, const Faces& b) {
    double re = 0, im = 0;
#pragma omp parallel for reduction(+ : re, im)
    for (int j = first; j < last; j++) {
      const Complex s = a[j].dot(b[j]);
      re += s.real(), im += s.imag();
    }
    return {re, im};
  }

  // Slab j as a matrix over the values of its two faces, or of the first one
  // for the slab that ends the section.
  Matrix slab_matrix(int j, int last) const {
    const int left = n_face(j), right = j + 1 < last ? n_face(j + 1) : 0;
    Matrix d(left + right, left + right);
#pragma omp parallel for schedule(dynamic, 8)
    for (int c = 0; c < left + right; c++) {
      Vector x = Vector::Zero(left), y = Vector::Zero(right);
      (c < left ? x[c] : y[c - left]) = 1;
      Vector on_left = Vector::Zero(left), on_right = Vector::Zero(right);
      react(j, last, &x, right ? &y : nullptr, &on_left, right ? &on_right : nullptr);
      d.col(c) << on_left, on_right;
    }
    return d;
  }

  // The section solved by elimination of its faces, from the end of the range,
  // where what lies beyond is outgoing, to the source. Between checkpoints, as
  // many as keep it in memory, the way back outward is computed again.
  void eliminate_section(int first, int last, const Faces& b, Faces& x) const {
    const double largest = largest_face(first, last);
    const double needed = (last - first) * largest * largest * sizeof(Complex);
    const int stride =
        needed < p.memory - local_.bytes ? last - first : int(std::ceil(std::sqrt(last - first)));
    vector<Matrix> kept(last + 1), onward(last);
    // The reaction on face j of all that lies beyond it, from that on the next face.
    const auto step = [&](int j, const Matrix& beyond) {
      const Matrix d = slab_matrix(j, last);
      const int left = n_face(j), right = int(d.rows()) - left;
      if (right == 0) return d;
      const Matrix pivot = beyond + d.bottomRightCorner(right, right);
      onward[j] = -pivot.partialPivLu().solve(d.bottomLeftCorner(right, left));
      return Matrix(d.topLeftCorner(left, left) + d.topRightCorner(left, right) * onward[j]);
    };
    Matrix beyond;
    for (int j = last - 1; j >= first; j--) {
      if ((j + 1 - first) % stride == 0 && j + 1 < last) {
        kept[j + 1] = beyond;
        for (int i = j + 1; i < std::min(last, j + 1 + stride); i++) onward[i].resize(0, 0);
      }
      beyond = step(j, beyond);
    }
    const int n = n_face(first);
#pragma omp parallel for schedule(dynamic, 8)
    for (int c = 0; c < n; c++) beyond.col(c) += start_reaction(Vector::Unit(n, c));
    x[first] = beyond.partialPivLu().solve(b[first]);
    for (int a = first; a < last; a += stride) {
      const int end = std::min(last, a + stride);
      if (a > first) {
        beyond = kept[end];
        for (int j = end - 1; j >= a; j--) beyond = step(j, beyond);
      }
      for (int j = a; j < end && j + 1 < last; j++) x[j + 1] = onward[j] * x[j];
      for (int j = a; j < end; j++) onward[j].resize(0, 0);
    }
  }

  int largest_face(int first, int last) const {
    int largest = 0;
    for (int j = first; j < last; j++) largest = std::max(largest, n_face(j));
    return largest;
  }

  // Faces [first, last), everything beyond outgoing: GMRES, right
  // preconditioned so that its residual is that of the equations.
  bool solve_section(int first, int last) {
    if (local_.on_device) load_sweep(first, last);
    Faces b(last);
    for (int j = first; j < last; j++) b[j] = Vector::Zero(n_face(j));
    if (first == p.n_near) {
      b[first] = -near_reaction(b[first], true);
    } else {
      // The field u of the section before is the load: with D its reaction, E that
      // of what an echo leaves through, E (x - u) + D u + (what lies beyond) x = 0.
      Vector from = Vector::Zero(n_face(first));
      react(first - 1, last, &field_[first - 1], &field_[first], nullptr, &from);
      b[first] = start_reaction(field_[first]) - from;
      without_echo_[first] = field_[first];
    }
    const auto norm = [&](const Faces& v) { return std::sqrt(dot(first, last, v, v).real()); };
    const double size = norm(b);
    if (size == 0) {  // a source on the pressure-release surface
      for (int j = first; j < last; j++) field_[j] = b[j];
      return true;
    }
    Faces x(last), rest = b;
    for (int j = first; j < last; j++) x[j] = Vector::Zero(b[j].size());
    // The basis is restarted only when it has filled the memory: a restart can
    // stall on the echoes of steep steps in an elastic seabed.
    double vector_bytes = 0;
    for (int j = first; j < last; j++) vector_bytes += n_face(j) * sizeof(Complex);
    const int room =
        int(std::clamp((p.memory - local_.bytes) / vector_bytes, double(kBasis), 1e6));
    // The elimination costs about as much as one iteration per unknown of a face.
    const int affordable = largest_face(first, last);
    int used = 0;
    double error = 1;
    bool hopeless = false;
    vector<double> errors;
    while (error > p.tolerance && !hopeless) {
      vector<Faces> v(1, rest), swept;  // the basis, and what the sweeps make of it
      vector<Vector> columns;  // of the triangular factor of the Hessenberg matrix
      vector<Eigen::JacobiRotation<Complex>> turns;
      vector<Complex> g(1, norm(rest));
      for (int j = first; j < last; j++) v[0][j] /= g[0];
      for (int k = 0; k < room && error > p.tolerance && !hopeless; k++, used++) {
        Faces z(last), q(last);
        precondition(first, last, v[k], z);
        multiply(first, last, z, q);
        Vector h = Vector::Zero(k + 2);
        for (int pass = 0; pass < 2; pass++)
          for (int i = 0; i <= k; i++) {
            const Complex c = dot(first, last, v[i], q);
            h[i] += c;
#pragma omp parallel for
            for (int j = first; j < last; j++) q[j] -= c * v[i][j];
          }
        if (k < kKept)
          swept.push_back(std::move(z));
        else
          swept.clear();
        const double length = norm(q);
        h[k + 1] = length;
        for (int i = 0; i < k; i++) h.applyOnTheLeft(i, i + 1, turns[i].adjoint());
        Eigen::JacobiRotation<Complex> turn;
        turn.makeGivens(h[k], h[k + 1]);
        h.applyOnTheLeft(k, k + 1, turn.adjoint());
        Vector last_two(2);
        last_two << g[k], 0;
        last_two.applyOnTheLeft(0, 1, turn.adjoint());
        g[k] = last_two[0];
        g.push_back(last_two[1]);
        turns.push_back(turn);
        columns.push_back(h);
        error = std::abs(g[k + 1]) / size;
        hopeless = used >= kTrial && used * std::log(p.tolerance) / std::log(error) > affordable;
        errors.push_back(error);
        if (may_give_up && used >= 2 * kPace) {
          const double gained = std::log(errors[used - kPace] / error) / kPace;
          gave_up = !(gained * kPatience > std::log(error / p.tolerance));
          if (gave_up) return false;
        }
        if (length == 0) {
          used++;
          break;
        }
        for (int j = first; j < last; j++) q[j] /= length;
        v.push_back(std::move(q));
      }
      const int m = int(columns.size());
      Vector y(m);
      for (int i = m - 1; i >= 0; i--) {
        y[i] = g[i];
        for (int k = i + 1; k < m; k++) y[i] -= columns[k][i] * y[k];
        y[i] /= columns[i][i];
      }
      const bool kept = int(swept.size()) == m;
      Faces sum(last), step(last);
#pragma omp parallel for
      for (int j = first; j < last; j++) {
        sum[j] = Vector::Zero(b[j].size());
        for (int i = 0; i < m; i++) sum[j] += y[i] * (kept ? swept : v)[i][j];
      }
      if (!kept) precondition(first, last, sum, step);
      for (int j = first; j < last; j++) x[j] += (kept ? sum : step)[j];
      multiply(first, last, x, rest);
      for (int j = first; j < last; j++) rest[j] = b[j] - rest[j];
      error = norm(rest) / size;
      if (error <= 2 * p.tolerance) break;  // rounding can keep it just above the target
      hopeless |= !std::isfinite(error) || used > affordable;
    }
    if (!(error <= 2 * p.tolerance)) {  // or not a number: the sweeps can overflow
      gave_up = may_give_up;
      if (gave_up) return false;
      eliminate_section(first, last, b, x);
      multiply(first, last, x, rest);
      for (int j = first; j < last; j++) rest[j] = b[j] - rest[j];
      error = norm(rest) / size;
    }
    iterations = std::max(iterations, used);
    if (!(error <= residual)) residual = error;  // or not a number
    for (int j = first; j < last; j++) field_[j] = x[j];
    std::printf("section to %.6g: %d iterations, residual %.1e\n", p.r[last], used, error);
    // A residual recomputed after convergence may sit just above the target.
    return error <= 2 * p.tolerance;
  }

  void near_receivers(const vector<vector<int>>& in_slab, vector<Complex>& out) const {
    Vector on_port, given;
    vector<Vector> lines;
    near_problem(field_[near_end_], true, &on_port, &lines, &given);
#pragma omp parallel for schedule(dynamic)
    for (int j = 0; j < near_end_; j++)
      if (!in_slab[j].empty())
        sample(near_spec(), *near_->layout, j, lines, on_port, given, in_slab[j], out);
    if (!beginning_) return;
    beginning_->fields([&](const LocalSolver& from, const Spec& s, const Layout& t,
                           const vector<Vector>& on_lines, const Vector& port,
                           const Vector& values, double sign) {
      vector<Complex> part(out.size());
#pragma omp parallel for schedule(dynamic)
      for (int j = 0; j < p.n_open; j++)
        if (!in_slab[j].empty())
          sample(from, s, t, j, on_lines, port, values, in_slab[j], part);
      for (size_t i = 0; i < out.size(); i++) out[i] += sign * part[i];
    });
  }

  // Pressure in slab `slab` of a solved local problem at the receivers `which`.
  void sample(const Spec& s, const Layout& t, int slab, const vector<Vector>& lines,
              const Vector& port, const Vector& given, const vector<int>& which,
              vector<Complex>& out) const {
    sample(local_, s, t, slab, lines, port, given, which, out);
  }
  void sample(const LocalSolver& local, const Spec& s, const Layout& t, int slab,
              const vector<Vector>& lines, const Vector& port, const Vector& given,
              const vector<int>& which, vector<Complex>& out) const {
    const int nr = int(p.receiver_r.size()), rows = p.n_rows - p.n_absorber;
    const double r1 = p.r[slab], r2 = p.r[slab + 1];
    std::unordered_map<int, Matrix> known;
    for (int i : which) {
      const double t01 = (p.receiver_r[i] - r1) / (r2 - r1);
      if (t01 > 1 + 1e-9) continue;
      const vector<double> along = local.el.ref.lagrange(2 * t01 - 1);
      const auto edge = [&](int l) {
        return p.edge(slab, l) * (1 - t01) + p.edge(slab + 1, l) * t01;
      };
      for (size_t k = 0; k < p.receiver_z.size(); k++) {
        // On an interface, to rounding, a receiver is in the fluid.
        const double slack = 1e-9 * (edge(rows) - edge(0));
        if (p.receiver_z[k] < edge(0) - slack || p.receiver_z[k] > edge(rows) + slack) continue;
        const double z = std::clamp(p.receiver_z[k], edge(0), edge(rows));
        int e = 0;
        while (e < rows - 1 && z > edge(e + 1) + slack) e++;
        if (e < rows - 1 && z > edge(e + 1) - slack && p.kind(slab, e) != kFluid &&
            (p.kind(slab, e + 1) == kFluid || p.kind(slab, e) < kFluid))
          e++;
        if (p.kind(slab, e) < kFluid) continue;
        if (!known.count(e)) {
          const Vector row = local.row_field(s, t, e, lines, port, given);
          known[e] = element_pressure(local.el, s, t.rows[e], slab, e, row);
        }
        const vector<double> down =
            local.el.ref.lagrange(2 * (z - edge(e)) / (edge(e + 1) - edge(e)) - 1);
        Complex value = 0;
        for (int a = 0; a < local.n; a++)
          for (int b = 0; b < local.n; b++) value += along[a] * down[b] * known[e](a, b);
        out[k * nr + i] = value / std::sqrt(s.cylindrical ? local.el.r_near : p.receiver_r[i]);
      }
    }
  }

  // Pressure on the nodes of an element; in a solid, minus the mean stress.
  Matrix element_pressure(const Elements& el, const Spec& s, const RowLayout& row, int slab, int e,
                          const Vector& values) const {
    const int n = el.n, nf = el.fields(slab, e);
    const Elements::Parts parts = el.parts(slab, e, s.cylindrical);
    const vector<int>& out = parts.out;
    Vector u = Vector::Zero(n * n * nf), on_edge(out.size());
    for (size_t i = 0; i < out.size(); i++) {
      const int node = out[i] / nf, c = (slab - s.first) * p.order + node / n;
      const int q = row.position[(c * n + node % n) * kFields + Elements::field(nf, out[i] % nf)];
      on_edge[i] = u[out[i]] = q >= 0 ? values[q] : Complex(0);
    }
    u(parts.in) = parts.inward * on_edge;
    Matrix pressure(n, n);
    if (nf == 1) {
      for (int a = 0; a < n; a++)
        for (int b = 0; b < n; b++) pressure(a, b) = u[a * n + b];
      return pressure;
    }
    const double r1 = p.r[slab], half = .5 * (p.r[slab + 1] - r1);
    const double a0 = p.edge(slab, e), a1 = p.edge(slab, e + 1);
    const double b0 = p.edge(slab + 1, e), b1 = p.edge(slab + 1, e + 1);
    for (int a = 0; a < n; a++)
      for (int b = 0; b < n; b++) {
        const double t = .5 * (1 + el.ref.x[a]), v = .5 * (1 + el.ref.x[b]);
        const double zx = .5 * ((b0 - a0) * (1 - v) + (b1 - a1) * v);
        const double zy = .5 * ((a1 - a0) * (1 - t) + (b1 - b0) * t), r = r1 + 2 * half * t;
        Complex ur_x = 0, ur_y = 0, uz_y = 0;
        for (int c = 0; c < n; c++) {
          ur_x += el.ref.d(a, c) * u[2 * (c * n + b)];
          ur_y += el.ref.d(b, c) * u[2 * (a * n + c)];
          uz_y += el.ref.d(b, c) * u[2 * (a * n + c) + 1];
        }
        const double z = (a0 * (1 - t) + b0 * t) * (1 - v) + (a1 * (1 - t) + b1 * t) * v;
        const Material m = p.material(slab, e, r, z);
        // For sqrt(r) u the derivative of 1/sqrt(r) takes half the hoop strain.
        const bool curved = r > 0 && !(s.cylindrical && slab < el.p.n_open);
        const Complex hoop =
            curved ? u[2 * (a * n + b)] / r * (s.cylindrical ? 1. : .5) : Complex(0);
        const Complex divergence = (ur_x - zx * ur_y / zy) / half + uz_y / zy + hoop;
        pressure(a, b) = -(m.modulus - 4. / 3. * m.mu) * divergence;
      }
    return pressure;
  }
};

// ---------------------------------------------------------------------------
// Deck and output

class Deck {
 public:
  explicit Deck(const char* name) : file_(std::fopen(name, "rb")) {
    if (!file_) fail(string("cannot open ") + name);
  }
  ~Deck() { std::fclose(file_); }
  template <class T>
  vector<T> read(size_t count) {
    vector<T> out(count);
    if (count && std::fread(out.data(), sizeof(T), count, file_) != count)
      fail("the deck ends early");
    return out;
  }

 private:
  std::FILE* file_;
};

Problem read_problem(const char* name) {
  Deck deck(name);
  const auto magic = deck.read<char>(8);
  if (string(magic.begin(), magic.end()) != "STAR0002") fail("star.in is no STAR deck");
  const auto n = deck.read<int>(12);
  const auto run = deck.read<double>(3);
  Problem p;
  p.order = n[0], p.n_slabs = n[1], p.n_rows = n[2], p.n_absorber = n[3];
  p.n_near = n[6], p.floor = n[7], p.n_open = n[11];
  p.frequency = run[0], p.tolerance = run[1];
  p.memory = run[2] * 1e9;
  if (p.n_near < 1 || p.n_near > p.n_slabs - 2) fail("the near zone must end two slabs early");
  if (p.n_open >= p.n_near) fail("the echo's own slabs must end inside the near zone");
  if (p.order < 2 || p.n_rows < 1 || p.n_absorber < 0 || p.n_absorber >= p.n_rows ||
      *std::min_element(n.begin(), n.end()) < 0)
    fail("a count of the deck is out of range");
  const double k0 = 2 * kPi * p.frequency / kReferenceSpeed;
  const auto scaled = [&](vector<double> values) {
    for (double& v : values) v *= k0;
    return values;
  };
  p.r = scaled(deck.read<double>(p.n_slabs + 1));
  p.z = scaled(deck.read<double>(size_t(p.n_slabs + 1) * (p.n_rows + 1)));
  p.kinds = deck.read<int>(size_t(p.n_slabs) * p.n_rows);
  p.media_of = deck.read<int>(size_t(p.n_slabs) * p.n_rows);
  const auto media = deck.read<double>(5 * n[4]);
  const auto profiles = deck.read<int>(n[4]);
  const auto within = [](const vector<int>& values, int low, int high) {
    return std::all_of(values.begin(), values.end(),
                       [&](int v) { return low <= v && v <= high; });
  };
  if (!within(p.kinds, kVoid, kSolid) || !within(p.media_of, 0, n[4] - 1) ||
      !within(profiles, -1, n[5] - 1))
    fail("the deck names a row kind, a medium or a profile that does not exist");
  for (int m = 0; m < n[4]; m++) {
    const double* q = &media[5 * m];
    p.media.push_back({q[0], lossy(q[1], q[2]), lossy(q[3], q[4]), profiles[m]});
  }
  for (int i = 0; i < n[5]; i++) {
    const auto size = deck.read<int>(2);
    Profile profile;
    profile.r = scaled(deck.read<double>(size[0]));
    profile.z = scaled(deck.read<double>(size[1]));
    const auto values = deck.read<double>(2 * size_t(size[0]) * size[1]);
    for (size_t k = 0; k < values.size(); k += 2)
      profile.speed.push_back(lossy(values[k], values[k + 1]));
    p.profiles.push_back(profile);
  }
  const auto depths = scaled(deck.read<double>(n[8]));
  const auto amplitudes = deck.read<double>(2 * n[8]);
  p.receiver_r = scaled(deck.read<double>(n[9]));
  p.receiver_z = scaled(deck.read<double>(n[10]));
  // A point source exp(ikR)/R, R in metres, loads the axis with 2/rho.
  const Reference ref(p.order);
  p.source = Vector::Zero(p.n_rows * p.order + 1);
  for (int i = 0; i < n[8]; i++) {
    const auto edges = p.z.begin();
    const int e = int(std::upper_bound(edges, edges + p.n_rows + 1, depths[i]) - edges) - 1;
    if (e < 0 || e >= p.n_rows || p.kind(0, e) != kFluid) fail("a source is not in a fluid");
    const double top = p.edge(0, e), height = p.edge(0, e + 1) - top;
    const auto l = ref.lagrange(2 * (depths[i] - top) / height - 1);
    const Complex amplitude(amplitudes[2 * i], amplitudes[2 * i + 1]);
    for (int a = 0; a <= p.order; a++)
      p.source[e * p.order + a] +=
          2 * l[a] / p.media[p.medium(0, e)].density * amplitude * k0 / std::sqrt(p.r[p.n_near]);
  }
  return p;
}

void write_field(const char* name, const Problem& p, const Solver& solver,
                 const vector<Complex>& field) {
  std::FILE* file = std::fopen(name, "wb");
  if (!file) fail(string("cannot write ") + name);
  const int head[5] = {int(p.receiver_z.size()), int(p.receiver_r.size()), solver.iterations,
                       solver.sections, solver.on_device()};
  const double run[2] = {p.frequency, solver.residual};
  vector<Complex> out(field);
  for (Complex& v : out) v = std::conj(v);
  const bool written = std::fwrite(head, sizeof(int), 5, file) == 5 &&
                       std::fwrite(run, sizeof(double), 2, file) == 2 &&
                       std::fwrite(out.data(), sizeof(Complex), out.size(), file) == out.size();
  if (std::fclose(file) || !written) fail(string("cannot write ") + name);
}

// Solve a problem and write its field; false where the solver gave it up.
bool run(const Problem& problem, bool may_give_up, bool may_use_device) {
  Solver solver(problem, may_use_device);
  solver.may_give_up = may_give_up;
  if (!solver.run()) {
    if (solver.gave_up) return false;
    char text[128];
    std::snprintf(text, sizeof text, "no convergence: residual %.1e after %d iterations",
                  solver.residual, solver.iterations);
    fail(text);
  }
  const vector<Complex> field = solver.receivers();
  write_field("star.out", problem, solver, field);
  return true;
}

bool solve(const Problem& problem, bool may_give_up) {
  try {
    return run(problem, may_give_up, true);
  } catch (const star_cuda::Failure& failure) {
    std::printf("CUDA, %s: solved again on the processor\n", failure.what());
    return run(problem, may_give_up, false);
  }
}

}  // namespace

int main() {
  // No memory left, most often: a throw in a parallel loop reaches no catch here.
  std::set_terminate([] {
    try {
      if (const auto thrown = std::current_exception()) std::rethrow_exception(thrown);
    } catch (const std::bad_alloc&) {
      std::fprintf(stderr, "star error: not enough memory\n");
    } catch (const std::exception& error) {
      std::fprintf(stderr, "star error: %s\n", error.what());
    }
    std::_Exit(1);
  });
  std::FILE* second = std::fopen("star_second.in", "rb");
  if (second) std::fclose(second);
  if (!solve(read_problem("star.in"), second != nullptr)) {
    std::printf("the iterations stall: solved again on the second mesh\n");
    solve(read_problem("star_second.in"), false);
  }
  return 0;
}
