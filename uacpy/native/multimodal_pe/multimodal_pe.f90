! multimodal_pe - one-way wide-angle sound propagation in a layered fluid
! waveguide, by projection of the depth operator on sine functions.
!
! The pressure is expanded on phi_m(z) = sqrt(2/H) sin(m pi z/H), the
! coefficients are marched in range with a rational approximation of the
! one-way propagator. Theory: T. He and W. Guo, "Wide-angle multimodal
! parabolic equations: modelling of directional sound propagation in stratified
! range-dependent fluid waveguides", Proc. R. Soc. A 482, 20251036 (2026),
! doi:10.1098/rspa.2025.1036.
!
! Time convention inside: exp(-i omega t). The field is written conjugated,
! so an outgoing wave leaves the program as exp(-i k r).
!
! Input, multimodal_pe.in, list-directed text; units Hz, m, m/s, g/cm3, dB per
! wavelength:
!   title
!   frequency, reference sound speed
!   source depth
!   depth the absorber starts at, its thickness, its strength
!   basis functions, Pade terms, degree of the Pade numerator
!   band of (kr/k0)^2 - 1 a step cut at a receiver is fitted on
!   number of beam-pattern rows; each: angle (degrees, down positive), amplitude
!   number of receiver depths; the depths
!   number of receiver ranges; the ranges, increasing
!   number of media, in order of range from 0; each: length of its range
!     steps, number of them, number of layers; each layer: top, bottom,
!     density, number of nodes; each node: depth, speed, attenuation
!
! Output, multimodal_pe.out, unformatted stream: the numbers of depths, ranges
! and basis functions (4-byte integers); frequency, depths, ranges (8-byte
! reals); the pressure (16-byte complex), depth fastest, for a source of unit
! amplitude at 1 m, 0 at zero range.

module kinds
  implicit none
  integer, parameter :: dp = kind(1.0d0)
  real(dp), parameter :: pi = 3.14159265358979323846_dp
  complex(dp), parameter :: ci = (0.0_dp, 1.0_dp)
contains
  subroutine fail(message)
    character(*), intent(in) :: message
    write (*, '(2a)') 'multimodal_pe error: ', message
    stop 1
  end subroutine fail

  subroutine check(info, what)
    integer, intent(in) :: info
    character(*), intent(in) :: what
    character(12) :: text
    if (info /= 0) then
      write (text, '(i0)') info
      call fail(what//' failed, LAPACK info = '//trim(text))
    end if
  end subroutine check
end module kinds


module media
  ! The waveguide as a sequence of media, each constant in range.
  use kinds
  implicit none

  type :: layer_t
    real(dp) :: top, bottom, rho
    real(dp), allocatable :: z(:), c(:), alpha(:)   ! linear between nodes
  end type layer_t

  type :: medium_t
    real(dp) :: dr, start            ! range step, range it starts at
    integer :: n_steps
    type(layer_t), allocatable :: layers(:)
  end type medium_t

contains

  subroutine sample(layer, z, c, alpha)
    type(layer_t), intent(in) :: layer
    real(dp), intent(in) :: z
    real(dp), intent(out) :: c, alpha
    integer :: i, n
    real(dp) :: t
    n = size(layer%z)
    if (n == 1 .or. z <= layer%z(1)) then
      c = layer%c(1); alpha = layer%alpha(1)
    else if (z >= layer%z(n)) then
      c = layer%c(n); alpha = layer%alpha(n)
    else
      i = 1
      do while (z > layer%z(i + 1))
        i = i + 1
      end do
      t = (z - layer%z(i))/(layer%z(i + 1) - layer%z(i))
      c = (1 - t)*layer%c(i) + t*layer%c(i + 1)
      alpha = (1 - t)*layer%alpha(i) + t*layer%alpha(i + 1)
    end if
  end subroutine sample

  integer function layer_at(medium, z)
    type(medium_t), intent(in) :: medium
    real(dp), intent(in) :: z
    do layer_at = 1, size(medium%layers) - 1
      if (z < medium%layers(layer_at)%bottom) return
    end do
    layer_at = size(medium%layers)
  end function layer_at

  complex(dp) function wavenumber(omega, c, alpha)
    ! alpha in dB per wavelength
    real(dp), intent(in) :: omega, c, alpha
    wavenumber = omega/c*(1 + ci*alpha*log(10.0_dp)/(40*pi))
  end function wavenumber
end module media


module operators
  ! Matrices of the projected depth operator. A product of two basis
  ! functions is a sum of two cosines, so every matrix is assembled from the
  ! cosine moments  t(q) = int g(z) cos(q pi z/H) dz,  q = 0..2N.
  use kinds
  use media
  implicit none

  integer, parameter :: n_gauss = 16
  real(dp) :: gauss_x(n_gauss), gauss_w(n_gauss)

  type :: domain_t
    integer :: n                  ! number of basis functions
    real(dp) :: depth, pml, h     ! physical depth, absorber, their sum
    real(dp) :: strength          ! of the absorber
    real(dp) :: omega
    complex(dp), allocatable :: t_pml(:)   ! moments of the stretching factor
  end type domain_t

contains

  subroutine init_gauss()
    integer :: i, k
    real(dp) :: x, p0, p1, p2, dp1
    do i = 1, n_gauss
      x = cos(pi*(i - 0.25_dp)/(n_gauss + 0.5_dp))
      do
        p0 = 1; p1 = x
        do k = 2, n_gauss
          p2 = ((2*k - 1)*x*p1 - (k - 1)*p0)/k
          p0 = p1; p1 = p2
        end do
        dp1 = n_gauss*(x*p1 - p0)/(x*x - 1)
        x = x - p1/dp1
        if (abs(p1/dp1) < 1.0e-15_dp) exit
      end do
      gauss_x(i) = x
      gauss_w(i) = 2/((1 - x*x)*dp1**2)
    end do
  end subroutine init_gauss

  subroutine add_cosines(t, theta, weight)
    ! t(q) = t(q) + weight cos(q theta), by the Chebyshev recurrence
    complex(dp), intent(inout) :: t(0:)
    real(dp), intent(in) :: theta
    complex(dp), intent(in) :: weight
    real(dp) :: a, b, next, twice
    integer :: q
    a = 1; b = cos(theta); twice = 2*b
    do q = 0, ubound(t, 1)
      t(q) = t(q) + weight*a
      next = twice*b - a
      a = b; b = next
    end do
  end subroutine add_cosines

  subroutine add_constant(dom, t, a, b, g)
    ! g constant on [a, b]
    type(domain_t), intent(in) :: dom
    complex(dp), intent(inout) :: t(0:)
    real(dp), intent(in) :: a, b
    complex(dp), intent(in) :: g
    real(dp) :: s
    integer :: q
    t(0) = t(0) + g*(b - a)
    do q = 1, ubound(t, 1)
      s = q*pi/dom%h
      t(q) = t(q) + g*(sin(s*b) - sin(s*a))/s
    end do
  end subroutine add_constant

  integer function panels(dom, a, b)
    ! 2.5 periods of the fastest cosine per Gauss panel
    type(domain_t), intent(in) :: dom
    real(dp), intent(in) :: a, b
    panels = max(1, ceiling((b - a)*dom%n/(2.5_dp*dom%h)))
  end function panels

  subroutine init_absorber(dom)
    ! Complex stretching s(z) = 1 + i strength x^2 of the absorber (He & Guo,
    ! eq. 2.20), x = (z - D)/d.
    type(domain_t), intent(inout) :: dom
    integer :: i, k, np
    real(dp) :: half, z, x
    allocate (dom%t_pml(0:2*dom%n))
    dom%t_pml = 0
    np = panels(dom, dom%depth, dom%h) + 1
    half = dom%pml/(2*np)
    do i = 1, np
      do k = 1, n_gauss
        z = dom%depth + half*(2*i - 1 + gauss_x(k))
        x = (z - dom%depth)/dom%pml
        call add_cosines(dom%t_pml, z*pi/dom%h, &
                         half*gauss_w(k)*(1 + ci*dom%strength*x**2))
      end do
    end do
  end subroutine init_absorber

  subroutine mass(dom, t, a)
    ! a(m,n) = int g phi_m phi_n
    type(domain_t), intent(in) :: dom
    complex(dp), intent(in) :: t(0:)
    complex(dp), intent(out) :: a(:, :)
    integer :: m, n
    !$omp parallel do private(m)
    do n = 1, dom%n
      do m = 1, dom%n
        a(m, n) = (t(abs(m - n)) - t(m + n))/dom%h
      end do
    end do
  end subroutine mass

  subroutine assemble(dom, medium, b, a)
    ! The projected equation  b u'' + a u = 0, with
    !   b = int phi phi/rho,   a = int k^2 phi phi/rho - s,
    ! s being the term in the depth derivative, d (1/rho d p/dz)/dz. The
    ! flux (1/rho) dp/dz is continuous and dp/dz is not, so s is formed as
    ! D R^-1 D with R the projection of rho on cosines, rather than from the
    ! projection of 1/rho: the error then falls as N^-3 instead of N^-1
    ! (the factorisation rule of L. Li, J. Opt. Soc. Am. A 13, 1870, 1996).
    type(domain_t), intent(in) :: dom
    type(medium_t), intent(in) :: medium
    complex(dp), intent(out) :: b(:, :), a(:, :)
    complex(dp), allocatable :: tb(:), tk(:), tr(:), r(:, :), work(:)
    integer, allocatable :: pivot(:)
    complex(dp) :: k2, query(1)
    real(dp) :: half, z, c, alpha, lo, hi
    integer :: i, j, k, l, m, n, np, info, nn

    nn = dom%n
    allocate (tb(0:2*nn), tk(0:2*nn), tr(0:2*nn))
    tb = 0; tk = 0; tr = 0
    do l = 1, size(medium%layers)
      associate (lay => medium%layers(l))
        if (lay%bottom <= lay%top) cycle
        call add_constant(dom, tb, lay%top, lay%bottom, cmplx(1/lay%rho, kind=dp))
        call add_constant(dom, tr, lay%top, lay%bottom, cmplx(lay%rho, kind=dp))
        if (size(lay%z) == 1) then
          k2 = wavenumber(dom%omega, lay%c(1), lay%alpha(1))**2
          call add_constant(dom, tk, lay%top, lay%bottom, k2/lay%rho)
        else
          ! panels break at the profile's own nodes
          do j = 0, size(lay%z)
            lo = lay%top; hi = lay%bottom
            if (j > 0) lo = max(lo, lay%z(j))
            if (j < size(lay%z)) hi = min(hi, lay%z(j + 1))
            if (hi <= lo) cycle
            np = panels(dom, lo, hi)
            half = (hi - lo)/(2*np)
            do i = 1, np
              do k = 1, n_gauss
                z = lo + half*(2*i - 1 + gauss_x(k))
                call sample(lay, z, c, alpha)
                k2 = wavenumber(dom%omega, c, alpha)**2
                call add_cosines(tk, z*pi/dom%h, half*gauss_w(k)*k2/lay%rho)
              end do
            end do
          end do
        end if
      end associate
    end do
    associate (lay => medium%layers(size(medium%layers)))
      n = size(lay%z)
      k2 = wavenumber(dom%omega, lay%c(n), lay%alpha(n))**2
      tb = tb + dom%t_pml/lay%rho
      tk = tk + dom%t_pml*k2/lay%rho
      tr = tr + dom%t_pml*lay%rho
    end associate

    call mass(dom, tb, b)
    call mass(dom, tk, a)

    allocate (r(0:nn, 0:nn), pivot(nn + 1))
    !$omp parallel do private(m)
    do n = 0, nn
      do m = 0, n
        r(m, n) = (tr(n - m) + tr(m + n))/dom%h
        if (m == 0) r(m, n) = r(m, n)/sqrt(2.0_dp)
        if (n == 0) r(m, n) = r(m, n)/sqrt(2.0_dp)
      end do
    end do
    call zsytrf('U', nn + 1, r, nn + 1, pivot, query, -1, info)
    allocate (work(max(nn + 1, int(real(query(1))))))
    call zsytrf('U', nn + 1, r, nn + 1, pivot, work, size(work), info)
    call check(info, 'the factorisation of the density matrix')
    call zsytri('U', nn + 1, r, nn + 1, pivot, work, info)
    call check(info, 'the inversion of the density matrix')
    !$omp parallel do private(m)
    do n = 1, nn
      do m = 1, nn
        a(m, n) = a(m, n) - (m*pi/dom%h)*(n*pi/dom%h)*r(min(m, n), max(m, n))
      end do
    end do
  end subroutine assemble

  subroutine change_medium(dom, old, new, u)
    ! Conserve energy across a step of the medium: p/sqrt(rho c) is kept.
    type(domain_t), intent(in) :: dom
    type(medium_t), intent(in) :: old, new
    complex(dp), intent(inout) :: u(:)
    complex(dp), allocatable :: t(:), v(:)
    real(dp), allocatable :: edges(:)
    real(dp) :: lo, hi, half, mid, z, g
    integer :: i, j, k, m, n, np, l1, l2
    logical :: constant

    allocate (edges(0))
    call collect(old); call collect(new)
    call sort(edges)
    allocate (t(0:2*dom%n), v(dom%n))
    t = 0
    do i = 1, size(edges) - 1
      lo = edges(i); hi = edges(i + 1)
      if (hi - lo < 1.0e-9_dp*dom%h) cycle
      mid = (lo + hi)/2
      l1 = layer_at(old, mid); l2 = layer_at(new, mid)
      constant = size(old%layers(l1)%z) == 1 .and. size(new%layers(l2)%z) == 1
      if (constant) then
        call add_constant(dom, t, lo, hi, cmplx(ratio(mid) - 1, kind=dp))
      else
        np = panels(dom, lo, hi)
        half = (hi - lo)/(2*np)
        do j = 1, np
          do k = 1, n_gauss
            z = lo + half*(2*j - 1 + gauss_x(k))
            g = ratio(z) - 1
            if (g /= 0) call add_cosines(t, z*pi/dom%h, &
                                         cmplx(half*gauss_w(k)*g, kind=dp))
          end do
        end do
      end if
    end do
    if (all(t == 0)) return
    !$omp parallel do private(m) if (dom%n >= 1000)
    do n = 1, dom%n
      v(n) = u(n)
      do m = 1, dom%n
        v(n) = v(n) + (t(abs(m - n)) - t(m + n))/dom%h*u(m)
      end do
    end do
    u = v

  contains

    subroutine collect(medium)
      type(medium_t), intent(in) :: medium
      integer :: l
      do l = 1, size(medium%layers)
        edges = [edges, medium%layers(l)%top]
      end do
      edges = [edges, dom%h]
    end subroutine collect

    subroutine sort(x)
      real(dp), intent(inout) :: x(:)
      real(dp) :: held
      integer :: p, q
      do p = 2, size(x)
        held = x(p)
        q = p - 1
        do while (q >= 1)
          if (x(q) <= held) exit
          x(q + 1) = x(q)
          q = q - 1
        end do
        x(q + 1) = held
      end do
    end subroutine sort

    real(dp) function ratio(at)
      real(dp), intent(in) :: at
      real(dp) :: c1, c2, unused
      call sample(old%layers(l1), at, c1, unused)
      call sample(new%layers(l2), at, c2, unused)
      ratio = sqrt(new%layers(l2)%rho*c2/(old%layers(l1)%rho*c1))
    end function ratio
  end subroutine change_medium
end module operators


module propagator
  ! Rational approximation of exp(i s (sqrt(1 + x) - 1)), s = k0 dr, as
  ! d0 + sum_l d_l/(1 + b_l x).
  use kinds
  implicit none
contains

  subroutine step_coefficients(s, n, degree, b, d, d0)
    ! The [degree/n] Pade approximant. With degree n - 1 it vanishes for
    ! steeply evanescent waves; with degree n it keeps them undamped.
    real(dp), intent(in) :: s
    integer, intent(in) :: n, degree
    complex(dp), intent(out) :: b(n), d(n), d0
    complex(dp) :: c(0:2*n), p(0:n), q(0:n)
    complex(dp) :: x, numerator
    integer :: k, l
    c(0) = 1
    c(1) = ci*s/2
    do k = 0, 2*n - 2
      c(k + 2) = -((4*k + 2)*(k + 1)*c(k + 1) + s*s*c(k))/(4*(k + 2)*(k + 1))
    end do
    call pade(c, degree, n, p, q)
    call poles(q, n, b)
    do l = 1, n
      x = -1/b(l)
      numerator = p(n)
      do k = n - 1, 0, -1
        numerator = numerator*x + p(k)
      end do
      d(l) = numerator
      do k = 1, n
        if (k /= l) d(l) = d(l)/(1 - b(k)/b(l))
      end do
    end do
    d0 = 1 - sum(d)
  end subroutine step_coefficients

  subroutine pade(c, l, m, p, q)
    complex(dp), intent(in) :: c(0:)
    integer, intent(in) :: l, m
    complex(dp), intent(out) :: p(0:m), q(0:m)
    complex(dp) :: a(m, m), rhs(m)
    integer :: i, j, pivot(m), info
    a = 0
    do j = 1, m
      do i = 1, m
        if (l + i - j >= 0) a(i, j) = c(l + i - j)
      end do
    end do
    do i = 1, m
      rhs(i) = -c(l + i)
    end do
    call zgesv(m, 1, a, m, pivot, rhs, m, info)
    call check(info, 'the Pade system')
    q(0) = 1
    q(1:m) = rhs
    p = 0
    do i = 0, l
      do j = 0, min(i, m)
        p(i) = p(i) + q(j)*c(i - j)
      end do
    end do
  end subroutine pade

  subroutine poles(q, n, b)
    ! q(x) = prod (1 + b_l x): the b_l are minus the reciprocal roots, the
    ! eigenvalues of a companion matrix.
    integer, intent(in) :: n
    complex(dp), intent(in) :: q(0:n)
    complex(dp), intent(out) :: b(n)
    complex(dp) :: a(n, n), unused(1, 1), work(8*n)
    real(dp) :: rwork(2*n)
    integer :: i, info
    a = 0
    a(1, :) = -q(1:n)
    do i = 2, n
      a(i, i - 1) = 1
    end do
    call zgeev('N', 'N', n, a, n, b, unused, 1, unused, 1, work, size(work), &
               rwork, info)
    call check(info, 'the Pade root search')
    b = -b
  end subroutine poles

  subroutine partial_coefficients(s, n, b, xi_min, xi_max, d, d0)
    ! Weights of a shorter step s on the poles of the full step, so that a
    ! receiver inside a step costs no extra solve: a least-squares fit over
    ! the propagating band [xi_min, xi_max], evanescent waves weakly weighted.
    real(dp), intent(in) :: s, xi_min, xi_max
    integer, intent(in) :: n
    complex(dp), intent(in) :: b(n)
    complex(dp), intent(out) :: d(n), d0
    integer, parameter :: n_band = 200, n_tail = 40
    complex(dp) :: a(n_band + n_tail, n + 1), rhs(n_band + n_tail), work(64*(n + 1))
    real(dp) :: xi, weight
    integer :: i, info
    do i = 1, n_band + n_tail
      if (i <= n_band) then
        xi = (xi_min + xi_max)/2 - (xi_max - xi_min)/2*cos(pi*(i - 0.5_dp)/n_band)
        weight = 1
      else
        xi = -1 - 10*(real(i - n_band, dp)/n_tail)**2
        weight = 1.0e-3_dp
      end if
      a(i, 1) = weight
      a(i, 2:) = weight/(1 + b*xi)
      rhs(i) = weight*exp(ci*s*(sqrt(cmplx(1 + xi, 0.0_dp, dp)) - 1))
    end do
    call zgels('N', size(a, 1), n + 1, 1, a, size(a, 1), rhs, size(rhs), work, &
               size(work), info)
    call check(info, 'the partial-step fit')
    d0 = rhs(1)
    d = rhs(2:n + 1)
  end subroutine partial_coefficients
end module propagator


program multimodal_pe
  use omp_lib, only: omp_get_max_threads
  use kinds
  use media
  use operators
  use propagator
  implicit none

  type(domain_t) :: dom
  type(medium_t), allocatable :: medium(:)
  real(dp), allocatable :: zr(:), rr(:), beam_angle(:), beam_level(:), phi(:, :)
  real(dp) :: freq, c0, k0, zs, xi_min, xi_max
  integer :: n_terms, degree
  ! Media assembled and factorised together, one per thread up to this many.
  integer, parameter :: max_block = 4
  ! Basis size from which a loop over the poles of one step gains from threads.
  integer, parameter :: n_threaded = 200
  complex(dp), allocatable :: b(:, :), a(:, :), solved(:, :)
  complex(dp), allocatable :: bs(:, :, :), as(:, :, :), factor(:, :, :, :)
  complex(dp), allocatable :: pole(:, :), weight(:, :), weight0(:)
  complex(dp), allocatable :: u(:), rhs(:), p(:, :)
  integer, allocatable :: pivot(:, :, :)
  integer :: i, k, step, next_receiver, unit, block, held

  call read_deck('multimodal_pe.in')
  k0 = dom%omega/c0
  call init_gauss()
  call init_absorber(dom)

  allocate (phi(size(zr), dom%n), p(size(zr), size(rr)))
  do i = 1, dom%n
    phi(:, i) = sqrt(2/dom%h)*sin(i*pi*zr/dom%h)
  end do
  p = 0
  allocate (b(dom%n, dom%n), a(dom%n, dom%n), u(dom%n))
  next_receiver = 1

  ! The first medium: its eigenvectors give the starting field and carry it
  ! to any range exactly.
  call assemble(dom, medium(1), b, a)
  call first_medium(medium(1)%n_steps*medium(1)%dr)

  if (size(medium) > 1) then
    deallocate (b, a)
    block = min(max_block, omp_get_max_threads(), size(medium) - 1)
    allocate (pole(n_terms, block), weight(n_terms, block), weight0(block))
    allocate (rhs(dom%n), solved(dom%n, n_terms))
    allocate (bs(dom%n, dom%n, block), as(dom%n, dom%n, block))
    allocate (factor(dom%n, dom%n, n_terms, block), pivot(dom%n, n_terms, block))
    do i = 2, size(medium), block
      held = min(block, size(medium) - i + 1)
      call prepare(i, held)
      do k = 1, held
        call change_medium(dom, medium(i + k - 2), medium(i + k - 1), u)
        associate (med => medium(i + k - 1))
          do step = 1, med%n_steps
            call march(k, med%start + (step - 1)*med%dr, med%dr)
          end do
        end associate
      end do
    end do
  end if

  open (newunit=unit, file='multimodal_pe.out', access='stream', form='unformatted', &
        status='replace')
  write (unit) size(zr), size(rr), dom%n, freq, zr, rr, conjg(p)
  close (unit)

contains

  subroutine read_deck(name)
    character(*), intent(in) :: name
    integer :: u, ios, n, l, j, k
    real(dp) :: reached
    character(256) :: title
    open (newunit=u, file=name, status='old', action='read', iostat=ios)
    if (ios /= 0) call fail('cannot open '//name)
    read (u, '(a)') title
    read (u, *) freq, c0
    read (u, *) zs
    read (u, *) dom%depth, dom%pml, dom%strength
    read (u, *) dom%n, n_terms, degree
    read (u, *) xi_min, xi_max
    read (u, *) n
    allocate (beam_angle(n), beam_level(n))
    do j = 1, n
      read (u, *) beam_angle(j), beam_level(j)
    end do
    read (u, *) n
    allocate (zr(n))
    read (u, *) zr
    read (u, *) n
    allocate (rr(n))
    read (u, *) rr
    read (u, *) n
    if (n < 1) call fail('the deck holds no medium')
    allocate (medium(n))
    reached = 0
    do j = 1, size(medium)
      read (u, *) medium(j)%dr, medium(j)%n_steps, l
      if (l < 1 .or. medium(j)%n_steps < 1 .or. .not. medium(j)%dr > 0) &
        call fail('a medium needs a layer, a range step and a positive step length')
      medium(j)%start = reached
      reached = reached + medium(j)%n_steps*medium(j)%dr
      allocate (medium(j)%layers(l))
      do l = 1, size(medium(j)%layers)
        associate (lay => medium(j)%layers(l))
          read (u, *) lay%top, lay%bottom, lay%rho, n
          allocate (lay%z(n), lay%c(n), lay%alpha(n))
          do k = 1, n
            read (u, *) lay%z(k), lay%c(k), lay%alpha(k)
          end do
          if (n < 1 .or. .not. (lay%rho > 0 .and. all(lay%c > 0))) &
            call fail('a layer needs a node and a positive density and sound speed')
        end associate
      end do
    end do
    close (u)
    if (dom%n < 1 .or. n_terms < 1 .or. degree < n_terms - 1 .or. degree > n_terms) &
      call fail('the basis or the Pade degrees are out of range')
    if (.not. (freq > 0 .and. c0 > 0 .and. dom%depth > 0 .and. dom%pml > 0)) &
      call fail('the frequency, speed, depth and absorber must be positive')
    if (any(rr(2:) < rr(:size(rr) - 1))) call fail('the ranges must increase')
    if (size(rr) > 0) then
      if (rr(size(rr)) > reached*(1 + 1.0e-9_dp)) &
        call fail('a receiver lies past the last range step')
    end if
    dom%h = dom%depth + dom%pml
    dom%omega = 2*pi*freq
  end subroutine read_deck

  real(dp) function beam(angle)
    ! source amplitude at a grazing angle (radians, positive down)
    real(dp), intent(in) :: angle
    integer :: j, n
    real(dp) :: degrees, t
    n = size(beam_angle)
    degrees = angle*180/pi
    if (n == 0) then
      beam = 1
    else if (degrees <= beam_angle(1)) then
      beam = beam_level(1)
    else if (degrees >= beam_angle(n)) then
      beam = beam_level(n)
    else
      j = 1
      do while (degrees > beam_angle(j + 1))
        j = j + 1
      end do
      t = (degrees - beam_angle(j))/(beam_angle(j + 1) - beam_angle(j))
      beam = (1 - t)*beam_level(j) + t*beam_level(j + 1)
    end if
  end function beam

  subroutine source_vector(g)
    ! The source on the basis, each function split into its up- and
    ! down-going plane waves and each wave given the beam's level.
    complex(dp), intent(out) :: g(:)
    real(dp) :: c, alpha, k_source, kz, angle, up, down
    integer :: l, m
    l = layer_at(medium(1), zs)
    call sample(medium(1)%layers(l), zs, c, alpha)
    k_source = dom%omega/c
    do m = 1, dom%n
      kz = m*pi/dom%h
      angle = asin(min(kz/k_source, 1.0_dp))
      down = beam(angle); up = beam(-angle)
      g(m) = sqrt(2/dom%h)/2*(sin(kz*zs)*(down + up) &
                              + ci*cos(kz*zs)*(down - up))
    end do
    g = g/medium(1)%layers(l)%rho
  end subroutine source_vector

  subroutine first_medium(r_end)
    ! u(r) = V kr^(-1/2) exp(i kr r) V^-1 b^-1 g, kr^2 the eigenvalues.
    real(dp), intent(in) :: r_end
    complex(dp), allocatable :: m(:, :), lu(:, :), v(:, :), lambda(:), kr(:)
    complex(dp), allocatable :: g(:, :), work(:), at(:)
    complex(dp) :: query(1), unused(1, 1)
    real(dp), allocatable :: rwork(:)
    integer, allocatable :: piv(:)
    integer :: n, info, j
    n = dom%n
    allocate (m(n, n), lu(n, n), v(n, n), lambda(n), kr(n), g(n, 1), at(n))
    allocate (rwork(2*n), piv(n))
    lu = b
    m = a
    call source_vector(g(:, 1))
    call zgetrf(n, n, lu, n, piv, info)
    call check(info, 'the factorisation of the mass matrix')
    call zgetrs('N', n, n, lu, n, piv, m, n, info)
    call zgetrs('N', n, 1, lu, n, piv, g, n, info)
    call zgeev('N', 'V', n, m, n, lambda, unused, 1, v, n, query, -1, rwork, info)
    allocate (work(int(real(query(1)))))
    call zgeev('N', 'V', n, m, n, lambda, unused, 1, v, n, work, size(work), &
               rwork, info)
    call check(info, 'the eigenvalue search')
    kr = sqrt(lambda)
    ! the principal root of an evanescent mode may grow with range
    where (aimag(kr) < 0 .and. -aimag(kr) > real(kr)) kr = -kr
    m = v
    call zgesv(n, 1, m, n, piv, g, n, info)
    call check(info, 'the modal expansion of the source')
    at = g(:, 1)/sqrt(kr)
    do while (next_receiver <= size(rr))
      j = next_receiver
      if (rr(j) > r_end*(1 + 1.0e-12_dp) .and. size(medium) > 1) exit
      call store(j, matmul(v, at*exp(ci*kr*rr(j))))
      next_receiver = j + 1
    end do
    u = matmul(v, at*exp(ci*kr*r_end))
  end subroutine first_medium

  subroutine store(j, field)
    integer, intent(in) :: j
    complex(dp), intent(in) :: field(:)
    if (rr(j) > 0) p(:, j) = sqrt(2*pi/rr(j))*exp(ci*pi/4)*matmul(phi, field)
  end subroutine store

  subroutine prepare(first, count)
    ! The matrices of `count` media from `first`, and for each the factors
    ! of (1 - b_l) b + b_l/k0^2 a, complex symmetric, one per pole.
    integer, intent(in) :: first, count
    complex(dp), allocatable :: work(:)
    complex(dp) :: query(1)
    integer :: j, l, n, info, status, size_work
    n = dom%n
    do j = 1, count
      call step_coefficients(k0*medium(first + j - 1)%dr, n_terms, degree, &
                             pole(:, j), weight(:, j), weight0(j))
    end do
    call zsytrf('U', n, factor, n, pivot, query, -1, info)
    size_work = max(n, int(real(query(1))))
    status = 0
    !$omp parallel private(work, info)
    allocate (work(size_work))
    !$omp do schedule(dynamic)
    do j = 1, count
      call assemble(dom, medium(first + j - 1), bs(:, :, j), as(:, :, j))
    end do
    !$omp do collapse(2) schedule(dynamic) reduction(max:status)
    do j = 1, count
      do l = 1, n_terms
        factor(:, :, l, j) = (1 - pole(l, j))*bs(:, :, j) &
                             + pole(l, j)/k0**2*as(:, :, j)
        call zsytrf('U', n, factor(:, :, l, j), n, pivot(:, l, j), work, &
                    size_work, info)
        status = max(status, abs(info))
      end do
    end do
    !$omp end parallel
    call check(status, 'the factorisation of a range step')
  end subroutine prepare

  subroutine march(k, r, dr)
    ! One step dr from range r in the k-th medium held, with the receivers it
    ! passes.
    integer, intent(in) :: k
    real(dp), intent(in) :: r, dr
    complex(dp) :: d(n_terms), d0
    real(dp) :: s
    integer :: l, info, j
    call zsymv('U', dom%n, (1.0_dp, 0.0_dp), bs(:, :, k), dom%n, u, 1, (0.0_dp, 0.0_dp), rhs, 1)
    !$omp parallel do private(info) if (dom%n >= n_threaded)
    do l = 1, n_terms
      solved(:, l) = rhs
      call zsytrs('U', dom%n, 1, factor(:, :, l, k), dom%n, pivot(:, l, k), &
                  solved(:, l), dom%n, info)
    end do
    do while (next_receiver <= size(rr))
      j = next_receiver
      s = rr(j) - r
      if (s > dr*(1 + 1.0e-9_dp)) exit
      if (s > dr*(1 - 1.0e-9_dp)) then
        d = weight(:, k); d0 = weight0(k)
      else
        call partial_coefficients(k0*s, n_terms, pole(:, k), xi_min, xi_max, d, d0)
      end if
      call store(j, exp(ci*k0*s)*(d0*u + matmul(solved, d)))
      next_receiver = j + 1
    end do
    u = exp(ci*k0*dr)*(weight0(k)*u + matmul(solved, weight(:, k)))
  end subroutine march
end program multimodal_pe
