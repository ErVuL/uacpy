# multimodal_pe: needs a Fortran compiler, OpenMP and LAPACK.
# make LAPACK_LIBS=-lopenblas  links an optimised LAPACK (several times faster
# than the reference one on range-dependent runs).

# make's built-in FC is f77
ifeq ($(origin FC),default)
FC = gfortran
endif
FFLAGS      ?= -O2
LAPACK_LIBS ?= -llapack -lblas

multimodal_pe: multimodal_pe.f90
	$(FC) $(FFLAGS) -fopenmp -o $@ $< $(LAPACK_LIBS)

clean:
	rm -f multimodal_pe *.mod *.o

.PHONY: clean
